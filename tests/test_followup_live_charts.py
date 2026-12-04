"""Charts must not invent scores, join unrelated losses, or control training."""

import json
from pathlib import Path

import pytest

from followup_analysis.live_charts import build_chart_data, collect_losses, write_live_charts
from followup_ops.recovery import Supervisor
from tests.test_followup_round_review import report


def fixture(tmp_path, values=(0,)):
    r = report(values)
    r.update(run=str(tmp_path / "outputs/run"), learning_curve=[], job_status_snapshot={})
    return r


def training(r, steps=100):
    r["rounds"].append(
        {
            "round": len(r["rounds"]),
            "training_round_complete": False,
            "evaluation": {"status": "in_progress", "metrics": None},
            "training": {
                "C1": {
                    "status": "training",
                    "committed_steps": steps,
                    "committed_rows": steps * 8,
                    "expected_rows": 2000,
                    "mean_objective": 0.2,
                }
            },
        }
    )
    return r


def event(steps, loss=0.4):
    return {
        "event": "train",
        "round": 1,
        "client": "C1",
        "steps": steps,
        "rows": steps * 8,
        "total_rows": 2000,
        "mean_objective": loss,
        "lr": 0.0001,
    }


def logfile(tmp_path, r, events):
    p = tmp_path / "_workspace/log/train.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(v) for v in events) + "\n{partial", encoding="utf-8")
    r["job_status_snapshot"] = {
        "protocol_sha": r["protocol_sha"],
        "run_dir": r["run"],
        "stdout": str(p),
    }
    return p


def test_incomplete_scores_and_final_test_are_excluded(tmp_path):
    r = training(fixture(tmp_path))
    r["final_test"] = {"macro_f1": 0.99}
    data = build_chart_data(r, {}, tmp_path)
    assert [v["round"] for v in data["rounds"]] == [0]
    assert data["recovery"]["value"] is None and data["completed_training_rounds"] == 0


def test_no_support_remains_missing_in_chart_data(tmp_path):
    r = fixture(tmp_path)
    r["rounds"][0]["evaluation"]["metrics"]["population_weighted"]["301"].update(
        f1=None, recall=None, support_boxes=0
    )
    data = build_chart_data(r, {}, tmp_path)
    assert data["rounds"][0]["classes"]["all"]["301"]["f1"] is None


def test_log_rollback_future_events_and_partial_tail(tmp_path):
    r = training(fixture(tmp_path))
    logfile(tmp_path, r, [event(50), event(150), event(100)])
    points = collect_losses(r, {}, tmp_path)
    assert [v["steps"] for v in points] == [50, 100]
    assert points[-1]["mean_objective"] == 0.2 and points[-1]["lr"] == 0.0001
    assert points[-1]["source"] == "verified_checkpoint_sidecar"


def test_history_survives_rotated_logs_but_rollback_prunes_future(tmp_path):
    r = training(fixture(tmp_path))
    logfile(tmp_path, r, [event(50), event(100)])
    previous = {"protocol_sha": r["protocol_sha"], "losses": collect_losses(r, {}, tmp_path)}
    r["job_status_snapshot"] = {}
    r["rounds"][-1]["training"]["C1"].update(committed_steps=50, committed_rows=400)
    assert [v["steps"] for v in collect_losses(r, previous, tmp_path)] == [50]


def test_other_protocol_history_and_log_cannot_pollute(tmp_path):
    r = training(fixture(tmp_path))
    logfile(tmp_path, r, [event(50)])
    previous = {"protocol_sha": "other", "losses": [event(25)]}
    r["job_status_snapshot"]["protocol_sha"] = "other"
    assert [v["steps"] for v in collect_losses(r, previous, tmp_path)] == [100]


def test_real_progress_summary_omits_log_paths_but_job_receipt_preserves_them(tmp_path):
    r = training(fixture(tmp_path))
    logfile(tmp_path, r, [event(50), event(100)])
    run = Path(r["run"])
    run.mkdir(parents=True)
    (run / "JOB_STATUS.json").write_text(json.dumps(r["job_status_snapshot"]))
    r["job_status_snapshot"] = {"status": "running"}
    points = collect_losses(r, {}, tmp_path)
    assert [v["steps"] for v in points] == [50, 100]
    assert points[-1]["lr"] == 0.0001


def test_integrity_error_hides_curves_and_losses(tmp_path):
    r = training(fixture(tmp_path))
    r["integrity_issues"] = [{"error": "mismatch"}]
    data = build_chart_data(r, {}, tmp_path)
    assert data["rounds"] == [] and data["losses"] == [] and data["learning_curve"] == []


@pytest.mark.parametrize("gate", ["CTO_GATE_OPEN", "MERGE_HEAD"])
def test_gate_blocks_artifact_writes(tmp_path, gate):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / gate).touch()
    with pytest.raises(RuntimeError):
        write_live_charts(fixture(tmp_path), tmp_path / "_workspace/charts", tmp_path)
    assert not (tmp_path / "_workspace").exists()


def test_output_must_not_be_input_run(tmp_path):
    r = fixture(tmp_path)
    with pytest.raises(ValueError):
        write_live_charts(r, Path(r["run"]), tmp_path)


def test_artifact_generation_and_unchanged_data_is_not_rewritten(tmp_path):
    r = training(fixture(tmp_path))
    logfile(tmp_path, r, [event(50), event(100)])
    output = tmp_path / "_workspace/charts"
    result = write_live_charts(r, output, tmp_path)
    assert result["changed"] and result["loss_points"] == 2
    assert (output / "overview.png").read_bytes().startswith(b"\x89PNG")
    assert "<svg" in (output / "overview.svg").read_text(encoding="utf-8")
    assert "계산 대기" in (output / "index.html").read_text(encoding="utf-8")
    before = (output / "metrics.json").read_bytes()
    r["checked_at_utc"] = "2026-12-05T00:00:00Z"
    assert not write_live_charts(r, output, tmp_path)["changed"]
    assert (output / "metrics.json").read_bytes() == before
    assert not (Path(r["run"]) / "STOP").exists()


def supervisor(tmp_path):
    s = Supervisor.__new__(Supervisor)
    s.root = tmp_path
    s.run = tmp_path / "outputs/run"
    s.run.mkdir(parents=True)
    s.config = {"live_charts_output": str(tmp_path / "_workspace/charts")}
    s._live_charts_signature = None
    s.state = {}
    s.events = []
    s.save = lambda **v: s.state.update(v)
    s.event = lambda kind, **v: s.events.append(kind)
    return s


def test_refresh_on_checkpoint_or_score_change_only(tmp_path, monkeypatch):
    s = supervisor(tmp_path)
    calls = []
    monkeypatch.setattr("followup_analysis.progress.build_report", lambda *a: fixture(tmp_path))

    def write(*a):
        calls.append(True)
        return {"changed": True, "path": "charts/index.html", "loss_points": 1}

    monkeypatch.setattr("followup_analysis.live_charts.write_live_charts", write)
    s.refresh_live_charts()
    s.refresh_live_charts()
    assert len(calls) == 1
    p = s.run / "round_01/C1.json"
    p.parent.mkdir()
    p.write_text("{}")
    s.refresh_live_charts()
    assert len(calls) == 2
    p = s.run / "validation/round_01/score.json"
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    s.refresh_live_charts()
    assert len(calls) == 3


def test_plot_failure_does_not_interrupt_training_and_retries(tmp_path, monkeypatch):
    s = supervisor(tmp_path)
    monkeypatch.setattr("followup_analysis.progress.build_report", lambda *a: fixture(tmp_path))

    def fail(*a):
        raise OSError("render failed")

    monkeypatch.setattr("followup_analysis.live_charts.write_live_charts", fail)
    s.refresh_live_charts()
    assert s.state["live_charts_warning"] == "render failed" and s._live_charts_signature is None
    assert not (s.run / "STOP").exists()


def test_disabled_chart_writer_does_not_touch_files(tmp_path):
    s = supervisor(tmp_path)
    s.config = {}
    s.refresh_live_charts()
    assert not s.state and not (tmp_path / "_workspace").exists()
