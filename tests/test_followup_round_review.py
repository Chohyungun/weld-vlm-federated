"""Continuation review must expose tradeoffs without controlling the live run."""

from copy import deepcopy

import pytest

from followup_analysis.round_review import build_round_review, write_round_review
from followup_ops.recovery import Supervisor


def metric(value):
    return {
        "f1": value,
        "recall": value,
        "tp": value * 100,
        "fp": 100 - value * 100,
        "fn": 100 - value * 100,
        "support_boxes": 100,
    }


def image_rates():
    return {"normal_false_positive_image_rate": 0.0, "parse_failure_rate_population_weighted": 0.0}


def report(values):
    rounds = []
    for number, value in enumerate(values):
        table = {c: metric(value) for c in ("100", "301")}
        m = {
            "macro_f1_population_weighted": value,
            "macro_f1_failure_sensitivity_population_weighted": value,
            "population_weighted": table,
            "per_client_population_weighted": {"C1": deepcopy(table), "C3": deepcopy(table)},
            "image_level": {
                "all": image_rates(),
                "clients": {"C1": image_rates(), "C3": image_rates()},
            },
        }
        rounds.append(
            {
                "round": number,
                "training_round_complete": number > 0,
                "training": {"C1": {"recorded_client_training_wall_seconds": 100}}
                if number
                else {},
                "evaluation": {
                    "status": "complete",
                    "metrics": m,
                    "score_sha256": f"score-{number}",
                },
            }
        )
    return {
        "checked_at_utc": "2026-12-04T00:00:00Z",
        "protocol_sha": "protocol",
        "completed_training_rounds": len(values) - 1,
        "planned_rounds": 10,
        "integrity_issues": [],
        "rounds": rounds,
    }


def test_baseline_has_no_training_benefit_or_plateau_decision():
    out = build_round_review(report([0]))
    assert out["recommendation"] == "await_first_completed_round"
    assert not out["alerts"] and not out["automatic_stop"]


def test_growth_is_not_paper_superiority_or_a_stop_command():
    out = build_round_review(report([0, 0.1, 0.2]))
    assert out["recommendation"] == "improving_continue_monitoring"
    assert out["comparisons"][-1]["macro_f1_change"] == pytest.approx(0.1)
    assert out["rounds"][-1]["recorded_client_training_wall_seconds"] == 100
    assert not out["automatic_stop"]


def test_one_flat_round_is_not_a_plateau_alert():
    out = build_round_review(report([0, 0.1, 0.1]))
    assert out["trained_rounds_without_new_macro_best"] == 1
    assert not any(a["kind"] == "macro_f1_plateau_review" for a in out["alerts"])


def test_two_flat_trained_rounds_prompt_review_but_do_not_stop():
    out = build_round_review(report([0, 0.1, 0.1, 0.1]))
    assert out["recommendation"] == "review_plateau_and_remaining_cost"
    assert out["trained_rounds_without_new_macro_best"] == 2
    assert not out["automatic_stop"]


def test_new_best_resets_plateau_history():
    out = build_round_review(report([0, 0.2, 0.1, 0.1, 0.3]))
    assert out["trained_rounds_without_new_macro_best"] == 0
    assert out["recommendation"] == "improving_continue_monitoring"


def test_macro_improvement_cannot_hide_slag_or_c1_loss():
    r = report([0, 0.2, 0.3])
    m = r["rounds"][-1]["evaluation"]["metrics"]
    m["population_weighted"]["301"] = metric(0.1)
    m["per_client_population_weighted"]["C1"] = {c: metric(0.1) for c in ("100", "301")}
    out = build_round_review(r)
    assert out["recommendation"] == "review_tradeoffs"
    assert any(a["kind"] == "class_metric_decline" and a["class"] == "301" for a in out["alerts"])
    assert any(
        a["kind"] == "client_distribution_macro_f1_decline" and a["scope"] == "C1"
        for a in out["alerts"]
    )


@pytest.mark.parametrize(
    "key", ["normal_false_positive_image_rate", "parse_failure_rate_population_weighted"]
)
def test_score_growth_cannot_hide_more_errors(key):
    r = report([0, 0.1])
    r["rounds"][-1]["evaluation"]["metrics"]["image_level"]["clients"]["C3"][key] = 0.2
    out = build_round_review(r)
    assert any(a["kind"] == "error_rate_increase" and a["scope"] == "C3" for a in out["alerts"])


def test_zero_recall_after_training_remains_visible():
    out = build_round_review(report([0, 0]))
    assert any(a["kind"] == "unresolved_zero_recall" for a in out["alerts"])
    assert out["trained_rounds_without_new_macro_best"] == 0


def test_absent_support_is_not_a_zero_performance_or_decline():
    r = report([0, 0.1])
    for row in r["rounds"]:
        m = row["evaluation"]["metrics"]
        m["per_client_population_weighted"]["C3"] = {
            c: {**metric(0), "f1": None, "recall": None, "support_boxes": 0} for c in ("100", "301")
        }
    out = build_round_review(r)
    assert out["rounds"][-1]["scope_macro_f1"]["C3"] is None
    assert not any(a.get("scope") == "C3" for a in out["alerts"])


def test_incomplete_round_cannot_enter_review():
    r = report([0, 0.8])
    r["completed_training_rounds"] = 0
    r["rounds"][1]["training_round_complete"] = False
    r["rounds"][1]["evaluation"].update(status="in_progress", metrics=None)
    out = build_round_review(r)
    assert [r["round"] for r in out["rounds"]] == [0]
    assert out["recommendation"] == "await_first_completed_round"


def test_integrity_failure_suppresses_all_performance_conclusions():
    r = report([0, 0.5])
    r["integrity_issues"] = [{"round": 1, "error": "tampered"}]
    out = build_round_review(r)
    assert out["recommendation"] == "review_evidence_integrity" and not out["rounds"]


def test_final_test_never_changes_continuation_review():
    r = report([0, 0.2, 0.2, 0.2])
    before = build_round_review(r)
    r["final_test"] = {"metrics": {"macro_f1": 1.0}}
    assert build_round_review(r) == before


def test_last_round_does_not_recommend_an_eleventh_round():
    r = report([0, 0.1])
    r["planned_rounds"] = 1
    assert build_round_review(r)["recommendation"] == "round_cap_reached_review_results"


def test_new_score_receipt_preserves_history_unchanged_score_does_not_write(tmp_path):
    output = tmp_path / "_workspace/review"
    first = build_round_review(report([0]))
    write_round_review(first, output, tmp_path)
    original = (output / "latest.json").read_bytes()
    first["checked_at_utc"] = "2026-12-05T00:00:00Z"
    assert not write_round_review(first, output, tmp_path)["changed"]
    assert (output / "latest.json").read_bytes() == original
    write_round_review(build_round_review(report([0, 0.2])), output, tmp_path)
    assert len(list((output / "history").glob("*.json"))) == 2
    assert not (tmp_path / "STOP").exists()


@pytest.mark.parametrize("gate", ["CTO_GATE_OPEN", "MERGE_HEAD"])
def test_write_gates_and_input_run_protection(tmp_path, gate):
    r = build_round_review(report([0]))
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / gate).touch()
    with pytest.raises(RuntimeError):
        write_round_review(r, tmp_path / "_workspace/review", tmp_path)
    with pytest.raises(ValueError):
        write_round_review(r, tmp_path / "outputs/run", tmp_path)


def supervisor(tmp_path):
    s = Supervisor.__new__(Supervisor)
    s.root = tmp_path
    s.run = tmp_path / "outputs/run"
    s.run.mkdir(parents=True)
    s.config = {"round_review_output": str(tmp_path / "_workspace/review")}
    s._round_review_signature = None
    s.state = {}
    s.events = []
    s.save = lambda **v: s.state.update(v)
    s.event = lambda kind, **v: s.events.append({"kind": kind, **v})
    return s


def test_observer_refreshes_only_when_new_completed_score_appears(tmp_path, monkeypatch):
    s = supervisor(tmp_path)
    calls = []

    def build(*a):
        calls.append(True)
        return report([0] if len(calls) == 1 else [0, 0.2])

    monkeypatch.setattr("followup_analysis.progress.build_report", build)
    s.review_completed_rounds()
    s.review_completed_rounds()
    assert len(calls) == 1
    path = s.run / "validation/round_01/score.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    s.review_completed_rounds()
    assert len(calls) == 2 and s.state["round_review"]["completed_training_rounds"] == 1
    assert not (s.run / "STOP").exists()


def test_observer_failure_does_not_control_training(tmp_path, monkeypatch):
    s = supervisor(tmp_path)

    def fail(*a):
        raise ValueError("invalid evidence")

    monkeypatch.setattr("followup_analysis.progress.build_report", fail)
    s.review_completed_rounds()
    assert s.state["round_review_warning"] == "invalid evidence"
    assert s._round_review_signature is None and not s.events and not (s.run / "STOP").exists()


def test_observer_without_opt_in_does_nothing(tmp_path):
    s = supervisor(tmp_path)
    s.config = {}
    s.review_completed_rounds()
    assert not s.state and not (tmp_path / "_workspace").exists()
