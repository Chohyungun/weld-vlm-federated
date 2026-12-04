"""Fault-oriented coverage for read-only reports of running experiments."""

from copy import deepcopy
from datetime import datetime, timezone
import json

import pytest

from followup_analysis.artifacts import write_artifacts
from followup_analysis.progress import build_report, digest, file_sha
from vlm.followup_runtime import validation_scores


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def fixture(tmp_path):
    repo = tmp_path
    run = repo / "outputs" / "run"
    run.mkdir(parents=True)
    rows = [
        {
            "image_id": "defect",
            "client": "C1",
            "split": "val",
            "skeleton": {"defects": [{"type": "100", "bbox_px": [0, 0, 10, 10]}]},
        },
        {"image_id": "normal", "client": "C1", "split": "val", "skeleton": {"defects": []}},
        {"image_id": "failure", "client": "C2", "split": "val", "skeleton": {"defects": []}},
    ]
    pairs = repo / "pairs.jsonl"
    pairs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    selection = [
        {"image_id": "defect", "stratum": "C1:100", "population": 10, "sample": 1},
        {"image_id": "normal", "stratum": "C1:normal", "population": 20, "sample": 1},
        {"image_id": "failure", "stratum": "C2:normal", "population": 30, "sample": 1},
    ]
    cfg = {
        "rounds": 2,
        "classes": ["100", "301"],
        "local_epochs": 1,
        "grad_accum": 1,
        "pairs_path": "pairs.jsonl",
        "aggregation_weighting": "examples",
        "validation": {"early_stopping": False, "select_best_checkpoint": False},
    }
    protocol = {
        "config": cfg,
        "source_hashes": {},
        "purpose": "synthetic_test_only",
        "train_ids": {"C1": ["train1"], "C2": ["train2"]},
        "validation_selection": selection,
        "pairs_sha256": file_sha(pairs),
    }
    protocol["sha256"] = digest(protocol)
    put(run / "protocol.json", protocol)
    good = json.dumps(
        {
            "defects": [{"iso_code": "100", "bbox_2d": [0, 0, 10, 10]}],
            "verdict": None,
            "cited_clauses": [],
        }
    )
    generations = [
        {"image_id": i, "text": text, "n_new_tokens": 10, "stop": stop, "seconds": 2}
        for i, text, stop in [
            ("defect", good, "eos"),
            ("normal", good, "eos"),
            ("failure", "{", "length_or_other"),
        ]
    ]
    return repo, run, protocol, rows, generations


def create_global(fixture, number):
    _, run, p, _, _ = fixture
    state = {
        "protocol_sha": p["sha256"],
        "round": number,
        "adapter_sha": f"adapter-{number}",
        "parent_sha": f"adapter-{number - 1}" if number else None,
    }
    if number:
        state.update(clients={}, weights={})
        for client in p["train_ids"]:
            identity = {
                "protocol_sha": p["sha256"],
                "round": number - 1,
                "client": client,
                "start_adapter_sha": f"adapter-{number - 1}",
            }
            saved = {
                "identity": identity,
                "status": "complete",
                "cursor": 1,
                "steps": 1,
                "supervised_tokens": 4,
                "loss_normalization_mass": 1,
                "loss_sum": 2,
                "train_seconds": 5,
                "adapter_sha": f"{client}-{number}",
            }
            path = run / f"round_{number:02d}" / f"{client}.json"
            put(path, saved)
            path.with_suffix(".pt").touch()
            state["clients"][client] = {"identity": identity, "adapter_sha": saved["adapter_sha"]}
            state["weights"][client] = 1
    path = run / "global" / f"round_{number:02d}.json"
    put(path, state)
    path.with_suffix(".pt").touch()


def create_evaluation(fixture, number=0, *, count=None, score=True, final=False):
    _, run, p, rows, generations = fixture
    selection = p["final_evaluation"]["selection"] if final else p["validation_selection"]
    binding = {
        "protocol_sha": p["sha256"],
        "adapter_sha": f"adapter-{number}",
        "round": number,
        "selection_sha": digest(selection),
    }
    records = [{"binding": binding, "generation": g} for g in generations]
    folder = run / "final_test" if final else run / "validation" / f"round_{number:02d}"
    for n, record in enumerate(records if count is None else records[:count]):
        put(folder / f"generation_{n:04d}.json", record)
    if score:
        result = {
            "binding": binding,
            **validation_scores(rows, generations, selection, p["config"]["classes"]),
        }
        result["generation_sha256"] = digest(records)
        result["score_sha256"] = digest(result)
        put(folder / "score.json", result)


def test_partial_generations_have_no_metrics(fixture):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture, count=2, score=False)
    report = build_report(run, repo)
    assert report["rounds"][0]["evaluation"]["status"] == "in_progress"
    assert report["rounds"][0]["evaluation"]["completed_images"] == 2
    assert report["learning_curve"] == []
    assert report["completed_training_rounds"] == 0
    assert not report["initial_baseline_complete"]


def test_baseline_not_training_and_failures_not_true_normals(fixture):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture)
    report = build_report(run, repo)
    metric = report["rounds"][0]["evaluation"]["metrics"]
    assert report["initial_baseline_complete"] and report["completed_training_rounds"] == 0
    assert metric["population_weighted"]["100"]["recall"] == 1
    assert metric["population_weighted"]["100"]["precision"] == pytest.approx(1 / 3)
    assert metric["population_weighted"]["100"]["f1"] == 0.5
    assert metric["population_weighted"]["301"]["recall"] is None
    assert metric["image_level"]["all"]["normal_false_positive_image_rate"] == 0.4
    assert metric["image_level"]["all"]["normal_failed_response_rate"] == 0.6
    assert metric["image_level"]["all"]["parse_failure_rate_population_weighted"] == 0.5
    assert metric["image_level"]["clients"]["C2"]["normal_false_positive_image_rate"] == 0
    assert metric["image_level"]["clients"]["C2"]["normal_failed_response_rate"] == 1
    assert not report["full_run_complete"] and not report["research_scope_complete"]


@pytest.mark.parametrize(
    "fault", ["score_hash", "generation_text", "missing_generation", "wrong_adapter"]
)
def test_bad_cache_never_enters_curve(fixture, fault):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture)
    folder = run / "validation/round_00"
    if fault == "missing_generation":
        (folder / "generation_0001.json").unlink()
    elif fault == "wrong_adapter":
        path = run / "global/round_00.json"
        data = json.loads(path.read_text())
        data["adapter_sha"] = "different"
        put(path, data)
    else:
        path = folder / ("score.json" if fault == "score_hash" else "generation_0001.json")
        data = json.loads(path.read_text())
        if fault == "score_hash":
            data["n_images"] = 100
        else:
            data["generation"]["text"] = "{}"
        put(path, data)
    report = build_report(run, repo)
    assert report["integrity_issues"] and not report["learning_curve"]


def test_self_checksummed_arithmetic_error_is_detected(fixture):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture)
    path = run / "validation/round_00/score.json"
    data = json.loads(path.read_text())
    data["primary_detection_metrics"]["population_weighted"]["100"]["recall"] = 0.75
    data["score_sha256"] = digest({k: v for k, v in data.items() if k != "score_sha256"})
    put(path, data)
    assert build_report(run, repo)["integrity_issues"]


def test_complete_round_requires_clients_and_matching_global_receipts(fixture):
    repo, run, *_ = fixture
    for number in (0, 1):
        create_global(fixture, number)
        create_evaluation(fixture, number)
    assert build_report(run, repo)["completed_training_rounds"] == 1
    path = run / "round_01/C1.json"
    data = json.loads(path.read_text())
    data["adapter_sha"] = "different"
    put(path, data)
    report = build_report(run, repo)
    assert report["completed_training_rounds"] == 0
    assert report["rounds"][1]["evaluation"]["metrics"] is None


def test_partial_client_not_complete_and_throughput_is_committed_wall_time(fixture):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_global(fixture, 1)
    path = run / "round_01/C1.json"
    data = json.loads(path.read_text())
    data.update(status="paused", cursor=0, steps=0)
    put(path, data)
    report = build_report(run, repo)
    assert report["completed_training_rounds"] == 0
    c = report["rounds"][1]["training"]["C1"]
    assert c["status"] == "paused" and c["committed_rows_per_recorded_second"] == 0


def test_final_test_unit_weights_need_no_class_stratum_and_requires_training_chain(fixture):
    repo, run, p, rows, generations = fixture
    test_rows = deepcopy(rows)
    for row in test_rows:
        row["split"] = "eval"
    path = repo / "test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in test_rows), encoding="utf-8")
    p["final_evaluation"] = {
        "path": "test.jsonl",
        "sha256": file_sha(path),
        "round": 2,
        "selection": [
            {"image_id": r["image_id"], "stratum": r["client"], "population": 1, "sample": 1}
            for r in test_rows
        ],
    }
    p["sha256"] = digest({k: v for k, v in p.items() if k != "sha256"})
    put(run / "protocol.json", p)
    for number in (0, 1, 2):
        create_global(fixture, number)
        create_evaluation(fixture, number)
    create_evaluation((repo, run, p, test_rows, generations), 2, final=True)
    report = build_report(run, repo)
    assert report["full_run_complete"] and report["final_test"]["status"] == "complete"
    assert (
        report["final_test"]["metrics"]["image_level"]["all"]["normal_false_positive_image_rate"]
        == 0.5
    )
    (run / "round_01/C1.json").unlink()
    report = build_report(run, repo)
    assert not report["full_run_complete"] and report["final_test"]["status"] == "integrity_error"


def test_report_is_read_only_and_stale_job_is_not_current_process_proof(fixture):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture)
    put(
        run / "JOB_STATUS.json",
        {"status": "running", "updated_at_utc": "2020-01-01T00:00:00+00:00"},
    )
    before = {p: file_sha(p) for p in run.rglob("*") if p.is_file()}
    report = build_report(run, repo, checked_at=datetime(2026, 12, 4, tzinfo=timezone.utc))
    assert report["job_status_snapshot"]["heartbeat_recent"] is False
    assert report["job_status_snapshot"]["live_process_independently_checked"] is False
    assert before == {p: file_sha(p) for p in run.rglob("*") if p.is_file()}


def test_output_guard_and_run_write_prohibition(fixture):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture)
    report = build_report(run, repo)
    with pytest.raises(ValueError):
        write_artifacts(report, run / "report", repo)
    (repo / ".git").mkdir()
    (repo / ".git/CTO_GATE_OPEN").touch()
    with pytest.raises(RuntimeError):
        write_artifacts(report, repo / "_workspace/report", repo)
    assert not (repo / "_workspace").exists()


def test_csv_has_explicit_weighting_and_no_windows_blank_rows(fixture):
    import csv

    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture)
    report = build_report(run, repo)
    output = repo / "_workspace/report"
    write_artifacts(report, output, repo)
    path = output / "learning_curve.csv"
    assert b"\r\r\n" not in path.read_bytes()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(report["learning_curve"])
    assert all(row["weighting"] == "population_weighted" for row in rows)


def test_fresh_worker_start_is_not_mislabeled_not_started(fixture):
    repo, run, *_ = fixture
    create_global(fixture, 0)
    create_evaluation(fixture)
    put(
        run / "JOB_STATUS.json",
        {
            "status": "running",
            "updated_at_utc": "2026-12-04T01:00:00+00:00",
            "last_event": {"event": "starting", "action": "client", "round": 1, "client": "C1"},
        },
    )
    report = build_report(
        run, repo, checked_at=datetime(2026, 12, 4, 1, 0, 15, tzinfo=timezone.utc)
    )
    client = report["rounds"][1]["training"]["C1"]
    assert client["status"] == "worker_started_no_committed_checkpoint"
    assert client["committed_rows"] == 0 and client["committed_steps"] == 0
    assert report["completed_training_rounds"] == 0
