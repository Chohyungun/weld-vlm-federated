"""Private XAI case planning, exact identities, and post-training execution gates."""

import copy
import json

import pytest

from inspection import server
from inspection.xai_queue import prepare_queue, verify_queue, require_completed_training


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    data = tmp_path / "data/processed/test"
    data.mkdir(parents=True)
    run = tmp_path / "outputs/followup_u/test"
    folder = run / "validation/round_00"
    folder.mkdir(parents=True)
    rows = []
    generations = []
    for iid, has_gold, pred in [
        ("tp", True, True),
        ("fp", False, True),
        ("fn", True, False),
        ("failure", True, None),
        ("normal", False, False),
    ]:
        image = tmp_path / "data" / f"{iid}.png"
        image.write_bytes(b"SYNTHETIC ONLY")
        row = {
            "image_id": iid,
            "split": "val",
            "client": "C1",
            "material": "ST",
            "width_px": 100,
            "height_px": 100,
            "image_path": str(image.relative_to(tmp_path)),
            "target_text": "SECRET GOLD",
            "skeleton": {
                "defects": [{"type": "100", "bbox_px": [0, 0, 10, 10]}] if has_gold else []
            },
        }
        rows.append(row)
        text = (
            "invalid response"
            if pred is None
            else json.dumps(
                {
                    "defects": [{"iso_code": "100", "bbox_2d": [0, 0, 10, 10]}] if pred else [],
                    "verdict": "판정불가",
                    "cited_clauses": [],
                }
            )
        )
        generations.append({"image_id": iid, "text": text})
    (data / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    protocol = {
        "config": {"rounds": 10, "classes": ["100", "2011", "301", "401"]},
        "pairs_sha256": server.file_sha(data / "pairs.jsonl"),
        "validation_selection": [{"image_id": r["image_id"]} for r in rows],
        "image_manifest": [
            {"image_id": r["image_id"], "sha256": server.file_sha(tmp_path / r["image_path"])}
            for r in rows
        ],
    }
    protocol["sha256"] = server.digest(protocol)
    (run / "protocol.json").write_text(json.dumps(protocol))
    binding = {
        "protocol_sha": protocol["sha256"],
        "adapter_sha": "adapter0",
        "round": 0,
        "selection_sha": server.digest(protocol["validation_selection"]),
    }
    (run / "global").mkdir()
    (run / "global/round_00.json").write_text(json.dumps(binding))
    records = [{"binding": binding, "generation": g} for g in generations]
    for n, record in enumerate(records):
        (folder / f"generation_{n:04d}.json").write_text(json.dumps(record))
    counts = {
        code: dict(
            tp=1 if code == "100" else 0, fp=1 if code == "100" else 0, fn=2 if code == "100" else 0
        )
        for code in protocol["config"]["classes"]
    }
    score = {
        "binding": binding,
        "generation_sha256": server.digest(records),
        "primary_detection_metrics": {"unweighted_observed_sample": counts},
    }
    score["score_sha256"] = server.digest(score)
    (folder / "score.json").write_text(json.dumps(score))
    rules = tmp_path / "corpus/rules"
    rules.mkdir(parents=True)
    (rules / "limits_v2_pilot.csv").write_text("material,defect_code,scope\n")
    for name in (
        "inspection/xai_queue.py",
        "scripts/explain_followup_gradcam.py",
        "followup_xai/gradcam.py",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic tool fixture")
    return server.Store(data, run)


def test_cpu_queue_covers_failures_and_detection_categories_without_gold_targets(
    tmp_path, monkeypatch
):
    store = fixture(tmp_path, monkeypatch)
    queue = prepare_queue(store, 0)
    assert queue == prepare_queue(store, 0)
    assert queue["category_counts"] == {
        "parse_failure": 1,
        "FN": 2,
        "FP": 1,
        "TP": 1,
        "empty_normal": 1,
    }
    assert queue["observed_counts"]["100"] == {"tp": 1, "fp": 1, "fn": 2}
    assert len(queue["cases"]) == 5 and len(queue["tasks"]) == 4
    failure = next(c for c in queue["cases"] if c["image_id"] == "failure")
    assert failure["explanation_state"] == "target_unavailable"
    missed = next(c for c in queue["cases"] if c["image_id"] == "fn")
    assert missed["targets"][0]["kind"] == "predicted_empty_defects_list_mean_log_probability"
    assert "ungenerated missed defect" in missed["FN_note"]
    assert "SECRET GOLD" not in json.dumps(queue) and "bbox_px" not in json.dumps(queue)
    assert verify_queue(queue, store) == queue["tasks"]


def test_final_queue_waits_for_requested_round_and_partial_round_is_not_available(
    tmp_path, monkeypatch
):
    store = fixture(tmp_path, monkeypatch)
    partial = store.run / "validation/round_10"
    partial.mkdir()
    (partial / "generation_0000.json").write_text("{}")
    queue = prepare_queue(store, "final")
    assert queue["requested_round"] == 10 and queue["status"] == "awaiting_completed_round"
    assert queue["available_rounds"] == [0] and not queue["tasks"]
    with pytest.raises(ValueError, match="not ready"):
        verify_queue(queue, store)


def test_queue_rejects_tampering_row_changes_and_score_mismatch(tmp_path, monkeypatch):
    store = fixture(tmp_path, monkeypatch)
    queue = prepare_queue(store, 0)
    bad = copy.deepcopy(queue)
    bad["tasks"][0]["input_sha256"] = "wrong"
    with pytest.raises(ValueError, match="checksum"):
        verify_queue(bad, store)
    store.rows["fn"]["target_text"] = "CHANGED LABEL ROW"
    with pytest.raises(ValueError, match="no longer matches"):
        verify_queue(queue, store)
    path = store.run / "validation/round_00/score.json"
    score = json.loads(path.read_text())
    score["primary_detection_metrics"]["unweighted_observed_sample"]["100"]["tp"] = 2
    score["score_sha256"] = server.digest({k: v for k, v in score.items() if k != "score_sha256"})
    path.write_text(json.dumps(score))
    with pytest.raises(ValueError, match="differ from saved"):
        prepare_queue(store, 0)


def test_execution_requires_full_completion_even_when_training_is_paused(tmp_path, monkeypatch):
    store = fixture(tmp_path, monkeypatch)
    progress = {
        "protocol_sha": store.protocol["sha256"],
        "status": "running",
        "completed_rounds": 1,
        "planned_rounds": 10,
    }
    path = store.run / "progress.json"
    path.write_text(json.dumps(progress))
    with pytest.raises(ValueError, match="deferred"):
        require_completed_training(store)
    progress.update(status="complete", completed_rounds=10)
    path.write_text(json.dumps(progress))
    require_completed_training(store)
    store.protocol["final_evaluation"] = {"path": "registered held-out data"}
    with pytest.raises(ValueError, match="deferred"):
        require_completed_training(store)


def test_queue_gpu_path_stops_before_model_loading_when_training_active(tmp_path, monkeypatch):
    from scripts import explain_followup_gradcam as cli

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)

    def active(*args):
        raise RuntimeError("active training")

    monkeypatch.setattr(cli, "assert_no_active_training", active)
    with pytest.raises(RuntimeError, match="active training"):
        cli.run(tmp_path / "outputs/followup_u/test", 10, [], [], queue={})
