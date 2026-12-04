"""Assemble verified saved evaluations; missing arms are never numerical zeros.

This adds no scoring rule, model execution or checkpoint-selection decision.
Cross-arm links require an explicit manifest and a protocol-level study_arm.
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

from followup_analysis.progress import build_report, digest, file_sha, read_json

CONTROL_ARMS = ("standalone_C1", "standalone_C2", "standalone_C3", "centralized")
CLASS_METRICS = (
    "precision",
    "recall",
    "f1",
    "tp",
    "fp",
    "fn",
    "support_boxes",
    "support_images_sample",
)
IMAGE_METRICS = (
    "images_sample",
    "population_weight",
    "parse_failure_images_sample",
    "parse_failure_rate_sample",
    "parse_failure_rate_population_weighted",
    "non_eos_images_sample",
    "non_eos_rate_population_weighted",
    "normal_images_sample",
    "normal_population_weight",
    "normal_false_positive_image_rate",
    "normal_failed_response_rate",
    "recorded_generation_seconds",
    "recorded_generation_tokens",
)
RELATED_SCOPE = (
    "F01",
    "F02",
    "F03",
    "F04",
    "F05",
    "F12",
    "F13",
    "F14",
    "F16",
    "F17",
    "F18",
    "F22",
    "F26",
)


def comparison_contract(protocol):
    """Conservative compatibility; it is not proof of equal training budgets."""
    cfg = protocol["config"]
    return {
        "evaluation": "development_validation",
        "pairs_sha256": protocol["pairs_sha256"],
        "selection": sorted(protocol["validation_selection"], key=lambda s: s["image_id"]),
        "classes": cfg["classes"],
        "inference": {
            k: cfg.get(k)
            for k in (
                "model_id",
                "model_revision",
                "coord_space",
                "recipe",
                "prompt_text_sha",
                "processor_kwargs",
                "chat_template_kwargs",
                "metadata_input",
            )
        },
        "generation_max_new_tokens": cfg["validation"].get("max_new_tokens"),
        "scoring_sources": {
            k: v
            for k, v in protocol["source_hashes"].items()
            if k.startswith("evaluation/") or k == "vlm/followup_runtime.py"
        },
    }


def evaluation_slot(arm, report, number):
    entry = next((r for r in report["rounds"] if r["round"] == number), None)
    base = {
        "arm": arm,
        "run": report["run"],
        "protocol_sha": report["protocol_sha"],
        "round": number,
        "evaluation": "development_validation",
        "metrics": None,
        "training_budget_alignment_verified": False,
    }
    if entry is None:
        return {**base, "status": "round_outside_protocol"}
    ev = entry["evaluation"]
    if ev["status"] != "complete":
        return {
            **base,
            "status": ev["status"],
            "completed_images": ev["completed_images"],
            "expected_images": ev["expected_images"],
            "error": ev.get("error"),
        }
    if number > 0 and not entry["training_round_complete"]:
        return {**base, "status": "training_incomplete"}
    if number > report["completed_training_rounds"]:
        return {**base, "status": "training_chain_incomplete"}
    return {
        **base,
        "status": "available",
        "metrics": ev["metrics"],
        "role": "initial_baseline" if number == 0 else "completed_round_validation",
        "score_sha256": ev["score_sha256"],
        "generation_sha256": ev["generation_sha256"],
        "checkpoint_binding": ev["binding"],
    }


def _tables(metrics):
    return {"all": metrics["population_weighted"], **metrics["per_client_population_weighted"]}


def _images(metrics):
    return {"all": metrics["image_level"]["all"], **metrics["image_level"]["clients"]}


def descriptive_comparison(left, right):
    result = {
        "left_arm": left["arm"],
        "right_arm": right["arm"],
        "direction": "right minus left",
        "left_status": left["status"],
        "right_status": right["status"],
        "class_differences": None,
        "image_differences": None,
        "uncertainty_computed_here": False,
        "causal_or_budget_matched_claim": False,
    }
    if left["status"] != "available" or right["status"] != "available":
        return {**result, "status": "unavailable"}
    a, b = _tables(left["metrics"]), _tables(right["metrics"])
    if set(a) != set(b) or any(set(a[s]) != set(b[s]) for s in a):
        return {**result, "status": "incompatible_metric_scopes"}
    if any(
        a[s][c][key] != b[s][c][key]
        for s in a
        for c in a[s]
        for key in ("support_boxes", "support_images_sample")
    ):
        return {**result, "status": "incompatible_gold_support"}
    rows = []
    for scope in sorted(a):
        for code in sorted(a[scope]):
            item = {"scope": scope, "class": code, "weighting": "population_weighted"}
            for metric in CLASS_METRICS:
                x, y = a[scope][code][metric], b[scope][code][metric]
                item[metric + "_difference"] = y - x if x is not None and y is not None else None
            rows.append(item)
    x, y = _images(left["metrics"]), _images(right["metrics"])
    image_rows = []
    for scope in sorted(set(x) | set(y)):
        item = {"scope": scope, "available_in_both": scope in x and scope in y}
        for metric in (
            "normal_false_positive_image_rate",
            "normal_failed_response_rate",
            "parse_failure_rate_population_weighted",
            "non_eos_rate_population_weighted",
        ):
            xv, yv = x.get(scope, {}).get(metric), y.get(scope, {}).get(metric)
            item[metric + "_difference"] = yv - xv if xv is not None and yv is not None else None
        image_rows.append(item)
    return {
        **result,
        "status": "descriptive_only",
        "class_differences": rows,
        "image_differences": image_rows,
        "interpretation": "Same frozen evaluation contract; training data/compute budgets and retraining variance are not established equal.",
    }


def manifest_template(protocol):
    return {
        "schema": "followup-comparison-manifest/v1",
        "base_protocol_sha": protocol["sha256"],
        "arms": {arm: None for arm in CONTROL_ARMS},
        "entry_contract": {
            "run": "local run directory",
            "protocol_sha": "exact immutable protocol sha256",
            "round": "explicit completed trained round (integer > 0)",
            "required_protocol_study_arm": "must equal this arm key; do not relabel existing federated runs",
        },
        "note": "Optional future evidence links only. Null arms mean not supplied; this file starts no experiment.",
    }


def build_postrun(run, repo, *, progress=None, manifest_path=None, scope_path=None):
    run, repo = Path(run).resolve(), Path(repo).resolve()
    main = progress if progress is not None else build_report(run, repo)
    protocol = read_json(run / "protocol.json")
    if (
        main["protocol_sha"] != protocol["sha256"]
        or digest({k: v for k, v in protocol.items() if k != "sha256"}) != protocol["sha256"]
    ):
        raise ValueError("Main analysis/protocol identity mismatch")
    contract = comparison_contract(protocol)
    manifest = read_json(manifest_path) if manifest_path else manifest_template(protocol)
    if (
        manifest.get("schema") != "followup-comparison-manifest/v1"
        or manifest.get("base_protocol_sha") != protocol["sha256"]
        or not isinstance(manifest.get("arms"), dict)
        or set(manifest["arms"]) - set(CONTROL_ARMS)
    ):
        raise ValueError("Comparison manifest identity/schema mismatch")
    arms = {
        "R0": evaluation_slot("R0", main, 0),
        "federated_final": evaluation_slot("federated_final", main, main["planned_rounds"]),
    }
    evidence_errors = []
    for arm in CONTROL_ARMS:
        link = manifest["arms"].get(arm)
        if link is None:
            arms[arm] = {
                "arm": arm,
                "status": "not_supplied",
                "metrics": None,
                "reason": "No current compatible control result was supplied. This is not a performance zero.",
            }
            continue
        try:
            if (
                not isinstance(link, dict)
                or not isinstance(link.get("round"), int)
                or isinstance(link.get("round"), bool)
                or link["round"] <= 0
            ):
                raise ValueError("Control link must specify an explicit trained round >0")
            control_run = (repo / link["run"]).resolve()
            if not (control_run / "protocol.json").is_file():
                arms[arm] = {
                    "arm": arm,
                    "status": "missing_run",
                    "metrics": None,
                    "run": str(control_run),
                }
                continue
            cp = read_json(control_run / "protocol.json")
            if cp["sha256"] != link["protocol_sha"]:
                raise ValueError("Control protocol differs from declared immutable identity")
            if cp.get("study_arm") != arm:
                raise ValueError(
                    "Control protocol study_arm does not certify the declared model role"
                )
            if arm.startswith("standalone_"):
                client = arm.removeprefix("standalone_")
                if set(cp["train_ids"]) != {client} or sorted(cp["train_ids"][client]) != sorted(
                    protocol["train_ids"][client]
                ):
                    raise ValueError(
                        "Standalone training IDs do not match the declared client data"
                    )
            else:
                combined = [i for ids in protocol["train_ids"].values() for i in ids]
                pooled = [i for ids in cp["train_ids"].values() for i in ids]
                if len(cp["train_ids"]) != 1 or sorted(pooled) != sorted(combined):
                    raise ValueError(
                        "Centralized arm must pool the same training IDs in one worker"
                    )
            if comparison_contract(cp) != contract:
                raise ValueError(
                    "Different frozen data/selection/classes/model/prompt/generation/scoring contract"
                )
            control = build_report(control_run, repo)
            arms[arm] = evaluation_slot(arm, control, link["round"])
            if arms[arm]["status"] == "integrity_error":
                evidence_errors.append({"arm": arm, "error": arms[arm].get("error")})
        except (ValueError, KeyError, TypeError, OSError) as exc:
            arms[arm] = {
                "arm": arm,
                "status": "incompatible_or_invalid",
                "metrics": None,
                "reason": str(exc),
            }
            evidence_errors.append({"arm": arm, "error": str(exc)})
    class_rows, image_rows = [], []

    def add(arm, number, kind, metrics):
        if metrics is None:
            return
        for scope, table in _tables(metrics).items():
            for code, values in table.items():
                class_rows.append(
                    {
                        "arm": arm,
                        "round": number,
                        "evaluation": kind,
                        "status": "complete",
                        "scope": scope,
                        "weighting": "population_weighted",
                        "class": code,
                        **{k: values[k] for k in CLASS_METRICS},
                    }
                )
        for scope, values in _images(metrics).items():
            image_rows.append(
                {
                    "arm": arm,
                    "round": number,
                    "evaluation": kind,
                    "status": "complete",
                    "scope": scope,
                    **{k: values[k] for k in IMAGE_METRICS},
                }
            )

    for item in main["rounds"]:
        if (
            item["evaluation"]["status"] == "complete"
            and item["round"] <= main["completed_training_rounds"]
        ):
            add(
                "R0" if item["round"] == 0 else "federated",
                item["round"],
                "development_validation",
                item["evaluation"]["metrics"],
            )
    for arm in CONTROL_ARMS:
        entry = arms[arm]
        if entry["status"] == "available":
            add(arm, entry["round"], "development_validation", entry["metrics"])
    final = main["final_test"]
    if final and final["status"] == "complete":
        add("federated", main["planned_rounds"], "final_development_test", final["metrics"])
    comparisons = [
        descriptive_comparison(arms[arm], arms["federated_final"]) for arm in ("R0", *CONTROL_ARMS)
    ]
    round_changes = [
        descriptive_comparison(
            arms["R0"], evaluation_slot(f"federated_R{item['round']}", main, item["round"])
        )
        for item in main["rounds"][1:]
        if item["training_round_complete"] and item["round"] <= main["completed_training_rounds"]
    ]
    scope = None
    if scope_path:
        source = read_json(scope_path)
        scope = {
            "path": str(Path(scope_path).resolve()),
            "sha256": file_sha(scope_path),
            "items": [item for item in source["items"] if item["id"] in RELATED_SCOPE],
            "statuses_copied_not_updated": True,
            "scope_completion_assessed_here": False,
        }
    return {
        "schema": "followup-postrun-analysis/v1",
        "run": str(run),
        "protocol_sha": protocol["sha256"],
        "purpose": protocol["purpose"],
        "snapshot_utc": main["checked_at_utc"],
        "planned_rounds": main["planned_rounds"],
        "completed_training_rounds": main["completed_training_rounds"],
        "all_training_and_scheduled_evaluation_complete": main["full_run_complete"],
        "research_scope_complete": False,
        "comparison_contract_sha": digest(contract),
        "comparison_manifest_sha256": file_sha(manifest_path) if manifest_path else None,
        "arms": arms,
        "class_metrics": class_rows,
        "image_metrics": image_rows,
        "planned_arm_comparisons": comparisons,
        "completed_round_vs_R0": round_changes,
        "round_status": [
            {
                "round": r["round"],
                "role": r["role"],
                "training_round_complete": r["training_round_complete"],
                "evaluation_status": r["evaluation"]["status"],
                "completed_images": r["evaluation"]["completed_images"],
                "expected_images": r["evaluation"]["expected_images"],
            }
            for r in main["rounds"]
        ],
        "final_development_test": {
            "status": final["status"],
            "completed_images": final["completed_images"],
            "expected_images": final["expected_images"],
        }
        if final
        else {"status": "not_registered"},
        "integrity_issues": main["integrity_issues"] + evidence_errors,
        "related_scope": scope,
        "worker_wall_times": main["worker_wall_times"],
        "uncertainty_readiness": {
            "tool": "scripts/report_followup_uncertainty.py",
            "executed_by_this_bundle": False,
            "scope": "Previously implemented fixed-development conditional image resampling only; no group/retraining uncertainty.",
        },
        "limitations": [
            "Unfinished and absent evaluations contribute no metric rows or zero-filled performance.",
            "Client scopes are simulated held-data distributions, not measurements from real factories.",
            "Comparisons require the same frozen evaluation contract; matching training budgets is a separate unverified question.",
            "R0 is the initial baseline, and smoke runs remain implementation diagnostics.",
            "Normal false alarms and failed normal responses remain separate; neither is accuracy.",
            "Final development test stays separate from validation. Prior exposure remains disclosed.",
            "Recorded wall time includes loading/I/O and is not measured GPU-active time, energy or operating cost.",
            "No inference, rescoring, best-model selection, early stopping, scope closure or expert-review requirement is added.",
        ],
        "comparison_manifest_template": manifest_template(protocol),
    }


def write_postrun(bundle, output, repo):
    output, repo = Path(output).resolve(), Path(repo).resolve()
    if not output.is_relative_to(repo / "_workspace") or output == repo / "_workspace":
        raise ValueError("Analysis output requires a named _workspace directory")
    input_runs = [bundle["run"], *[a["run"] for a in bundle["arms"].values() if a.get("run")]]
    if any(output.is_relative_to(Path(p).resolve()) for p in input_runs):
        raise ValueError("Cannot write into any input run")

    def gate():
        if any((repo / ".git" / n).exists() for n in ("CTO_GATE_OPEN", "MERGE_HEAD")):
            raise RuntimeError("Repository write gate or merge active")

    def save(name, text):
        gate()
        output.mkdir(parents=True, exist_ok=True)
        path = output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        gate()
        temporary.write_text(text, encoding="utf-8", newline="")
        gate()
        os.replace(temporary, path)

    def csv_text(rows, columns):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue()

    save("postrun.json", json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    save(
        "class_metrics.csv",
        csv_text(
            bundle["class_metrics"],
            ["arm", "round", "evaluation", "status", "scope", "weighting", "class", *CLASS_METRICS],
        ),
    )
    save(
        "image_metrics.csv",
        csv_text(
            bundle["image_metrics"],
            ["arm", "round", "evaluation", "status", "scope", *IMAGE_METRICS],
        ),
    )
    states = [
        {
            "arm": name,
            "status": item["status"],
            "round": item.get("round"),
            "run": item.get("run"),
            "reason": item.get("reason", item.get("error")),
        }
        for name, item in bundle["arms"].items()
    ]
    save("comparison_status.csv", csv_text(states, ["arm", "status", "round", "run", "reason"]))
    save(
        "comparison_manifest.example.json",
        json.dumps(bundle["comparison_manifest_template"], ensure_ascii=False, indent=2) + "\n",
    )
    lines = [
        "# Saved follow-up analysis",
        "",
        f"Completed training rounds: {bundle['completed_training_rounds']}/{bundle['planned_rounds']}.",
        f"Run purpose: {bundle['purpose']}. Research scope completion is not inferred.",
        "",
        "| Arm | Status |",
        "|---|---|",
        *[f"| {row['arm']} | {row['status']} |" for row in states],
        "",
        "Only complete, bound evaluations appear in the class/image CSVs. Blank numeric values mean undefined denominators; missing arms have no performance rows.",
        "",
        *["- " + note for note in bundle["limitations"]],
    ]
    save("POSTRUN.md", "\n".join(lines) + "\n")
    return [
        str(output / name)
        for name in (
            "postrun.json",
            "class_metrics.csv",
            "image_metrics.csv",
            "comparison_status.csv",
            "comparison_manifest.example.json",
            "POSTRUN.md",
        )
    ]
