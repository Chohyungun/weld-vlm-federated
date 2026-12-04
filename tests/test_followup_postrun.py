"""Post-run evidence contracts: absent controls and partial work are not scores."""

import csv
import json
from copy import deepcopy

import pytest

from followup_analysis.postrun import (
    build_postrun,
    descriptive_comparison,
    manifest_template,
    write_postrun,
)
from followup_analysis.progress import build_report, digest, file_sha
from vlm.followup_runtime import validation_scores


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def setup_run(repo, name="fed", *, arm=None, train_ids=None, selection_change=False):
    run = repo / "outputs" / name
    run.mkdir(parents=True)
    rows = [
        {
            "image_id": "defect",
            "client": "C1",
            "split": "val",
            "skeleton": {"defects": [{"type": "100", "bbox_px": [0, 0, 10, 10]}]},
        },
        {"image_id": "normal", "client": "C1", "split": "val", "skeleton": {"defects": []}},
    ]
    pairs = repo / "pairs.jsonl"
    if not pairs.exists():
        pairs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    selected = [
        {"image_id": "defect", "stratum": "C1:100", "population": 10, "sample": 1},
        {"image_id": "normal", "stratum": "C1:normal", "population": 20, "sample": 1},
    ]
    if selection_change:
        selected[0]["population"] += 1
    p = {
        "config": {
            "rounds": 2,
            "classes": ["100", "301"],
            "local_epochs": 1,
            "grad_accum": 1,
            "pairs_path": "pairs.jsonl",
            "aggregation_weighting": "examples",
            "validation": {"early_stopping": False, "select_best_checkpoint": False},
        },
        "source_hashes": {},
        "purpose": "synthetic_test_only",
        "pairs_sha256": file_sha(pairs),
        "train_ids": train_ids or {"C1": ["train1"], "C2": ["train2"]},
        "validation_selection": selected,
    }
    if arm:
        p["study_arm"] = arm
    p["sha256"] = digest(p)
    put(run / "protocol.json", p)
    return run, p, rows


def finish(run, p, rows, number, *, good=False, partial=False):
    state = {
        "protocol_sha": p["sha256"],
        "round": number,
        "adapter_sha": f"adapter-{number}",
        "parent_sha": f"adapter-{number - 1}" if number else None,
    }
    if number:
        state.update(clients={}, weights={})
        for client, ids in p["train_ids"].items():
            ident = {
                "protocol_sha": p["sha256"],
                "round": number - 1,
                "client": client,
                "start_adapter_sha": f"adapter-{number - 1}",
            }
            saved = {
                "identity": ident,
                "status": "complete",
                "cursor": len(ids),
                "steps": len(ids),
                "supervised_tokens": len(ids) * 4,
                "loss_normalization_mass": len(ids),
                "loss_sum": len(ids),
                "train_seconds": 5,
                "adapter_sha": f"{client}-{number}",
            }
            path = run / f"round_{number:02d}/{client}.json"
            put(path, saved)
            path.with_suffix(".pt").touch()
            state["clients"][client] = {"identity": ident, "adapter_sha": saved["adapter_sha"]}
            state["weights"][client] = len(ids)
    path = run / f"global/round_{number:02d}.json"
    put(path, state)
    path.with_suffix(".pt").touch()
    binding = {
        "protocol_sha": p["sha256"],
        "adapter_sha": state["adapter_sha"],
        "round": number,
        "selection_sha": digest(p["validation_selection"]),
    }
    text = json.dumps(
        {
            "defects": [{"iso_code": "100", "bbox_2d": [0, 0, 10, 10]}] if good else [],
            "verdict": "판정불가",
            "cited_clauses": [],
        }
    )
    gens = [
        {"image_id": "defect", "text": text, "n_new_tokens": 10, "stop": "eos", "seconds": 2},
        {
            "image_id": "normal",
            "text": "{",
            "n_new_tokens": 10,
            "stop": "length_or_other",
            "seconds": 2,
        },
    ]
    records = [{"binding": binding, "generation": g} for g in gens]
    folder = run / f"validation/round_{number:02d}"
    for idx, record in enumerate(records[:1] if partial else records):
        put(folder / f"generation_{idx:04d}.json", record)
    if not partial:
        score = {
            "binding": binding,
            **validation_scores(rows, gens, p["validation_selection"], p["config"]["classes"]),
        }
        score["generation_sha256"] = digest(records)
        score["score_sha256"] = digest(score)
        put(folder / "score.json", score)


def test_partial_round_missing_arms_and_undefined_denominators(tmp_path):
    run, p, rows = setup_run(tmp_path)
    finish(run, p, rows, 0)
    finish(run, p, rows, 1, partial=True)
    before = {str(f): file_sha(f) for f in run.rglob("*") if f.is_file()}
    bundle = build_postrun(run, tmp_path)
    assert bundle["completed_training_rounds"] == 0
    assert {r["round"] for r in bundle["class_metrics"]} == {0}
    assert bundle["arms"]["standalone_C1"]["status"] == "not_supplied"
    assert bundle["arms"]["standalone_C1"]["metrics"] is None
    assert bundle["arms"]["federated_final"]["status"] == "not_started"
    assert all(
        c["status"] == "unavailable" and c["class_differences"] is None
        for c in bundle["planned_arm_comparisons"]
    )
    empty = next(r for r in bundle["class_metrics"] if r["class"] == "301")
    assert empty["recall"] is None and empty["f1"] is None
    normal = next(r for r in bundle["image_metrics"] if r["scope"] == "all")
    assert normal["normal_false_positive_image_rate"] == 0
    assert normal["normal_failed_response_rate"] == 1
    assert before == {str(f): file_sha(f) for f in run.rglob("*") if f.is_file()}


def test_completed_round_comparison_and_schema_outputs(tmp_path):
    run, p, rows = setup_run(tmp_path)
    for n in range(3):
        finish(run, p, rows, n, good=n > 0)
    bundle = build_postrun(run, tmp_path)
    assert bundle["all_training_and_scheduled_evaluation_complete"]
    assert not bundle["research_scope_complete"]
    assert bundle["arms"]["federated_final"]["status"] == "available"
    comp = bundle["planned_arm_comparisons"][0]
    assert comp["status"] == "descriptive_only"
    item = next(r for r in comp["class_differences"] if r["scope"] == "all" and r["class"] == "100")
    assert (
        item["recall_difference"] == 1
        and item["f1_difference"] == 1
        and item["fn_difference"] == -10
    )
    output = tmp_path / "_workspace/report"
    files = write_postrun(bundle, output, tmp_path)
    assert len(files) == 6
    with (output / "class_metrics.csv").open(encoding="utf-8", newline="") as stream:
        written = list(csv.DictReader(stream))
    assert not any(r["arm"].startswith("standalone") for r in written)
    assert any(r["recall"] == "" and r["class"] == "301" for r in written)
    assert b"\r\r\n" not in (output / "class_metrics.csv").read_bytes()
    assert "not_supplied" in (output / "comparison_status.csv").read_text(encoding="utf-8")


def test_noncontiguous_round_cannot_be_reported_as_completed(tmp_path):
    run, p, rows = setup_run(tmp_path)
    for n in range(3):
        finish(run, p, rows, n)
    (run / "round_01/C1.json").unlink()
    report = build_report(run, tmp_path)
    assert report["completed_training_rounds"] == 0
    assert report["rounds"][2]["evaluation"]["status"] == "integrity_error"
    assert {r["round"] for r in report["learning_curve"]} == {0}
    bundle = build_postrun(run, tmp_path, progress=report)
    assert bundle["arms"]["federated_final"]["metrics"] is None


@pytest.mark.parametrize(
    ("arm", "train_ids"),
    [("standalone_C1", {"C1": ["train1"]}), ("centralized", {"pooled": ["train1", "train2"]})],
)
def test_explicit_compatible_control_is_descriptive_not_budget_proof(tmp_path, arm, train_ids):
    run, p, rows = setup_run(tmp_path)
    control, cp, _ = setup_run(tmp_path, "control", arm=arm, train_ids=train_ids)
    for n in range(3):
        finish(run, p, rows, n, good=True)
        finish(control, cp, rows, n, good=True)
    manifest = manifest_template(p)
    manifest["arms"][arm] = {"run": str(control), "protocol_sha": cp["sha256"], "round": 2}
    path = tmp_path / "manifest.json"
    put(path, manifest)
    bundle = build_postrun(run, tmp_path, manifest_path=path)
    assert bundle["arms"][arm]["status"] == "available"
    assert not bundle["arms"][arm]["training_budget_alignment_verified"]
    assert set(bundle["arms"][arm]["metrics"]["image_level"]["clients"]) == {"C1"}
    assert (
        bundle["arms"][arm]["metrics"]["image_level"]["clients"]["C1"][
            "normal_failed_response_rate"
        ]
        == 1
    )
    comp = next(c for c in bundle["planned_arm_comparisons"] if c["left_arm"] == arm)
    assert comp["status"] == "descriptive_only"
    assert all(
        r["recall_difference"] == 0 for r in comp["class_differences"] if r["class"] == "100"
    )


@pytest.mark.parametrize("defect", ["selection", "identity", "role", "training_ids"])
def test_incompatible_or_mislabeled_control_is_not_silently_compared(tmp_path, defect):
    run, p, rows = setup_run(tmp_path)
    finish(run, p, rows, 0)
    control, cp, _ = setup_run(
        tmp_path,
        "control",
        arm=None if defect == "role" else "standalone_C1",
        train_ids={"C1": ["wrong" if defect == "training_ids" else "train1"]},
        selection_change=defect == "selection",
    )
    manifest = manifest_template(p)
    manifest["arms"]["standalone_C1"] = {
        "run": str(control),
        "protocol_sha": "wrong" if defect == "identity" else cp["sha256"],
        "round": 2,
    }
    path = tmp_path / "manifest.json"
    put(path, manifest)
    bundle = build_postrun(run, tmp_path, manifest_path=path)
    assert bundle["arms"]["standalone_C1"]["status"] == "incompatible_or_invalid"
    assert bundle["arms"]["standalone_C1"]["metrics"] is None
    assert bundle["integrity_issues"]


def test_missing_declared_run_and_bad_manifest_are_distinct(tmp_path):
    run, p, rows = setup_run(tmp_path)
    finish(run, p, rows, 0)
    manifest = manifest_template(p)
    manifest["arms"]["centralized"] = {"run": "outputs/missing", "protocol_sha": "x", "round": 2}
    path = tmp_path / "manifest.json"
    put(path, manifest)
    bundle = build_postrun(run, tmp_path, manifest_path=path)
    assert bundle["arms"]["centralized"]["status"] == "missing_run"
    manifest["base_protocol_sha"] = "stale"
    put(path, manifest)
    with pytest.raises(ValueError, match="manifest identity"):
        build_postrun(run, tmp_path, manifest_path=path)


def test_wrong_gold_support_and_write_gate_are_rejected(tmp_path):
    run, p, rows = setup_run(tmp_path)
    for n in range(3):
        finish(run, p, rows, n)
    bundle = build_postrun(run, tmp_path)
    left, right = bundle["arms"]["R0"], deepcopy(bundle["arms"]["federated_final"])
    right["metrics"]["population_weighted"]["100"]["support_boxes"] += 1
    assert descriptive_comparison(left, right)["status"] == "incompatible_gold_support"
    with pytest.raises(ValueError):
        write_postrun(bundle, run / "analysis", tmp_path)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/MERGE_HEAD").touch()
    with pytest.raises(RuntimeError, match="write gate"):
        write_postrun(bundle, tmp_path / "_workspace/report", tmp_path)
    assert not (tmp_path / "_workspace").exists()
