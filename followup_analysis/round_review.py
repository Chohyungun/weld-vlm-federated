"""Review completed validation rounds; never control training or select a model."""

from __future__ import annotations

import json
import os
from pathlib import Path

from followup_analysis.progress import digest


POLICY = {
    "version": 1,
    "plateau_trained_rounds_without_new_best": 2,
    "comparison_tolerance": 1e-12,
    "automatic_stop": False,
    "meaning": "Descriptive review prompts, not significance tests or deployment thresholds.",
}


def supported_macro(table):
    values = [v["f1"] for v in table.values() if v["support_boxes"] > 0 and v["f1"] is not None]
    return sum(values) / len(values) if values else None


def snapshot(entry):
    m = entry["evaluation"]["metrics"]
    scopes = {"all": m["population_weighted"], **m["per_client_population_weighted"]}
    return {
        "round": entry["round"],
        "score_sha256": entry["evaluation"]["score_sha256"],
        "macro_f1": m["macro_f1_population_weighted"],
        "failure_sensitivity_macro_f1": m["macro_f1_failure_sensitivity_population_weighted"],
        "scope_macro_f1": {s: supported_macro(t) for s, t in scopes.items()},
        "classes": scopes,
        "image_level": m["image_level"],
        "recorded_client_training_wall_seconds": sum(
            v["recorded_client_training_wall_seconds"] for v in entry["training"].values()
        ),
    }


def build_round_review(report):
    result = {
        "schema": "followup-round-review/v1",
        "policy": dict(POLICY),
        "checked_at_utc": report["checked_at_utc"],
        "protocol_sha": report["protocol_sha"],
        "completed_training_rounds": report["completed_training_rounds"],
        "planned_rounds": report["planned_rounds"],
        "automatic_stop": False,
        "recommendation": "await_first_completed_round",
        "needs_review": False,
        "rounds": [],
        "comparisons": [],
        "alerts": [],
        "integrity_issues": report["integrity_issues"],
        "interpretation": [
            "Use only fixed development-validation results, never final-test scores for continuation.",
            "R0 is the untrained baseline; it does not count as a trained round in plateau detection.",
            "Client scopes mean the global model evaluated on that simulated client distribution.",
            "A client scope is not a standalone local model, field site, or causal contribution estimate.",
            "Paper superiority and standalone participation benefit require matched control models.",
            "Small changes are descriptive; no confidence, practical threshold, or no-harm guarantee is inferred.",
            "No STOP file, checkpoint selection, learning-rate change, or trainer command is produced.",
        ],
    }
    if report["integrity_issues"]:
        result.update(recommendation="review_evidence_integrity", needs_review=True)
        return result
    completed = report["completed_training_rounds"]
    for entry in report["rounds"]:
        if entry["round"] > completed:
            continue
        if entry["evaluation"]["status"] == "complete" and (
            entry["round"] == 0 or entry["training_round_complete"]
        ):
            result["rounds"].append(snapshot(entry))
    eps = POLICY["comparison_tolerance"]
    for previous, current in zip(result["rounds"], result["rounds"][1:]):
        if current["round"] != previous["round"] + 1:
            raise ValueError("Non-contiguous verified round comparison")
        changes = []
        for scope, table in current["classes"].items():
            for code, metric in table.items():
                before = previous["classes"][scope][code]
                for key in ("recall", "f1"):
                    if metric["support_boxes"] <= 0 or before["support_boxes"] <= 0:
                        continue
                    if metric[key] is not None and before[key] is not None:
                        changes.append(
                            {
                                "scope": scope,
                                "class": code,
                                "metric": key,
                                "before": before[key],
                                "after": metric[key],
                                "change": metric[key] - before[key],
                            }
                        )
        delta = (
            current["macro_f1"] - previous["macro_f1"]
            if current["macro_f1"] is not None and previous["macro_f1"] is not None
            else None
        )
        result["comparisons"].append(
            {
                "round": current["round"],
                "against_round": previous["round"],
                "macro_f1_change": delta,
                "class_changes": changes,
            }
        )
    trained = [r for r in result["rounds"] if r["round"] > 0]
    if not trained:
        return result
    latest = trained[-1]
    comparison = result["comparisons"][-1] if result["comparisons"] else None
    if comparison:
        result["alerts"].extend(
            {"kind": "class_metric_decline", **row}
            for row in comparison["class_changes"]
            if row["change"] < -eps
        )
        if comparison["macro_f1_change"] is not None and comparison["macro_f1_change"] < -eps:
            result["alerts"].append(
                {"kind": "overall_macro_f1_decline", "change": comparison["macro_f1_change"]}
            )
        previous = result["rounds"][-2]
        for scope, value in latest["scope_macro_f1"].items():
            before = previous["scope_macro_f1"][scope]
            if scope != "all" and value is not None and before is not None and value < before - eps:
                result["alerts"].append(
                    {
                        "kind": "client_distribution_macro_f1_decline",
                        "scope": scope,
                        "before": before,
                        "after": value,
                        "change": value - before,
                    }
                )
        current_images = {"all": latest["image_level"]["all"], **latest["image_level"]["clients"]}
        previous_images = {
            "all": previous["image_level"]["all"],
            **previous["image_level"]["clients"],
        }
        for scope, values in current_images.items():
            for key in (
                "normal_false_positive_image_rate",
                "parse_failure_rate_population_weighted",
            ):
                before, after = previous_images[scope][key], values[key]
                if before is not None and after is not None and after > before + eps:
                    result["alerts"].append(
                        {
                            "kind": "error_rate_increase",
                            "scope": scope,
                            "metric": key,
                            "before": before,
                            "after": after,
                            "change": after - before,
                        }
                    )
    for code, metric in latest["classes"]["all"].items():
        if metric["support_boxes"] > 0 and metric["recall"] == 0:
            result["alerts"].append(
                {
                    "kind": "unresolved_zero_recall",
                    "class": code,
                    "fn": metric["fn"],
                    "support_boxes": metric["support_boxes"],
                }
            )
    best, stale = None, 0
    for current in trained:
        value = current["macro_f1"]
        if value is None:
            best, stale = None, 0
        elif best is None or value > best + eps:
            best, stale = value, 0
        else:
            stale += 1
    result["trained_rounds_without_new_macro_best"] = stale
    if stale >= POLICY["plateau_trained_rounds_without_new_best"]:
        result["alerts"].append(
            {
                "kind": "macro_f1_plateau_review",
                "rounds_without_new_best": stale,
                "best_trained_macro_f1": best,
                "note": "May coexist with rare-class gains; review all metrics before deciding.",
            }
        )
    result["needs_review"] = bool(result["alerts"])
    result["recommendation"] = (
        "review_tradeoffs" if result["needs_review"] else "improving_continue_monitoring"
    )
    if stale >= POLICY["plateau_trained_rounds_without_new_best"]:
        result["recommendation"] = "review_plateau_and_remaining_cost"
    elif not comparison or comparison["macro_f1_change"] is None:
        result["recommendation"] = "insufficient_comparable_evidence"
    elif comparison["macro_f1_change"] <= eps and not result["needs_review"]:
        result["recommendation"] = "no_new_macro_gain_continue_monitoring"
    if completed == report["planned_rounds"]:
        result["recommendation"] = "round_cap_reached_review_results"
    return result


def write_round_review(review, output, repo):
    """Write a new evidence receipt only when completed scores or policy change."""
    output, repo = Path(output).resolve(), Path(repo).resolve()
    if not output.is_relative_to(repo / "_workspace") or output == repo / "_workspace":
        raise ValueError("Round review must use a named _workspace directory")
    review = dict(review)
    review["review_sha256"] = digest({k: v for k, v in review.items() if k != "checked_at_utc"})
    target = output / "latest.json"
    if target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        if old == review or (
            old.get("review_sha256") == review["review_sha256"]
            and digest(
                {k: v for k, v in old.items() if k not in ("checked_at_utc", "review_sha256")}
            )
            == review["review_sha256"]
        ):
            return {"changed": False, "path": str(target), "review": old}

    def guard():
        if any((repo / ".git" / name).exists() for name in ("CTO_GATE_OPEN", "MERGE_HEAD")):
            raise RuntimeError("Repository write gate or merge active")

    def save(path):
        guard()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        guard()
        os.replace(temp, path)

    archive = (
        output
        / "history"
        / f"R{review['completed_training_rounds']:02d}_{review['review_sha256'][:16]}.json"
    )
    save(archive)
    save(target)
    return {"changed": True, "path": str(target), "review": review}
