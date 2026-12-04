"""Build a progress report from verified checkpoint sidecars and evaluation JSON.

Incomplete evaluations have no metrics. Tensor integrity is checked separately
by the recovery supervisor.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path


from followup_analysis.score_checks import (
    digest as digest,
    file_sha as file_sha,
    read_json as read_json,
    finite as finite,
    ratio as ratio,
    same_number as same_number,
    checked_classes as checked_classes,
    check_overall as check_overall,
    selection_index as selection_index,
    selected_metadata as selected_metadata,
    global_metadata as global_metadata,
)


def image_summary(score, records, selection, classes, expected_clients, metadata):
    # Use the frozen parser on stored text; this performs no generation.
    from evaluation.adapters_v14 import reference_parse

    decisions = {v["image_id"]: v for v in score["parse_decisions"]}
    failed = {v["image_id"] for v in score["parse_failures"]}
    ids = set(selection)
    if (
        len(decisions) != len(score["parse_decisions"])
        or set(decisions) != ids
        or len(failed) != len(score["parse_failures"])
        or failed != {i for i, d in decisions.items() if d["outcome"] != "ok"}
    ):
        raise ValueError("Parse failure/decision coverage mismatch")
    rows = []
    for record in records:
        g = record["generation"]
        s = selection[g["image_id"]]
        parsed = reference_parse(g["text"], known_iso_codes=classes, scoring_iso_codes=classes)
        d = decisions[g["image_id"]]
        if parsed.outcome != d["outcome"] or parsed.reason != d["reason"]:
            raise ValueError("Stored parse decision differs from frozen parser")
        info = metadata[g["image_id"]]
        client = info["client"]
        rows.append(
            {
                "client": client,
                "weight": s["population"] / s["sample"],
                "normal": info["normal"],
                "failed": g["image_id"] in failed,
                "predicted_any": bool(parsed.kept),
                "non_eos": g["stop"] != "eos",
                "seconds": finite(g["seconds"], name="generation.seconds"),
                "tokens": finite(g["n_new_tokens"], name="generation.tokens"),
            }
        )

    def summarize(chosen):
        mass = sum(r["weight"] for r in chosen)
        normal = [r for r in chosen if r["normal"]]
        normal_mass = sum(r["weight"] for r in normal)
        return {
            "images_sample": len(chosen),
            "population_weight": mass,
            "parse_failure_images_sample": sum(r["failed"] for r in chosen),
            "parse_failure_rate_sample": ratio(sum(r["failed"] for r in chosen), len(chosen)),
            "parse_failure_rate_population_weighted": ratio(
                sum(r["weight"] for r in chosen if r["failed"]), mass
            ),
            "non_eos_images_sample": sum(r["non_eos"] for r in chosen),
            "non_eos_rate_population_weighted": ratio(
                sum(r["weight"] for r in chosen if r["non_eos"]), mass
            ),
            "normal_images_sample": len(normal),
            "normal_population_weight": normal_mass,
            "normal_false_positive_image_rate": ratio(
                sum(r["weight"] for r in normal if r["predicted_any"]), normal_mass
            ),
            "normal_failed_response_rate": ratio(
                sum(r["weight"] for r in normal if r["failed"]), normal_mass
            ),
            "recorded_generation_seconds": sum(r["seconds"] for r in chosen),
            "recorded_generation_tokens": sum(r["tokens"] for r in chosen),
        }

    all_images = summarize(rows)
    for key in (
        "normal_images_sample",
        "normal_population_weight",
        "normal_false_positive_image_rate",
        "normal_failed_response_rate",
    ):
        same_number(score["image_level"][key], all_images[key], f"image_level.{key}")
    if score["n_length_or_other"] != all_images["non_eos_images_sample"]:
        raise ValueError("Generation stop accounting mismatch")
    return {
        "all": all_images,
        "clients": {c: summarize([r for r in rows if r["client"] == c]) for c in expected_clients},
        "note": "No-box parse failures are not successful normal decisions. Non-EOS and parse failures are distinct.",
    }


def inspect_evaluation(run, protocol, number, metadata, *, final=False):
    selection = (
        protocol["final_evaluation"]["selection"] if final else protocol["validation_selection"]
    )
    by_id = selection_index(selection, final=final)
    folder = run / "final_test" if final else run / "validation" / f"round_{number:02d}"
    result = {
        "status": "not_started",
        "completed_images": 0,
        "expected_images": len(by_id),
        "metrics": None,
        "role": "final_development_test"
        if final
        else ("initial_baseline" if number == 0 else "round_validation"),
    }
    paths = sorted(folder.glob("generation_*.json"))
    score_path = folder / "score.json"
    if not paths and not score_path.exists():
        return result
    try:
        state = global_metadata(run, protocol, number)
        if state is None:
            raise ValueError("Evaluation exists without a global checkpoint")
        binding = {
            "protocol_sha": protocol["sha256"],
            "adapter_sha": state["adapter_sha"],
            "round": number,
            "selection_sha": digest(selection),
        }
        records = [read_json(path) for path in paths]
        generated_ids = [r["generation"]["image_id"] for r in records]
        if (
            len(set(generated_ids)) != len(records)
            or not set(generated_ids) <= set(by_id)
            or any(r["binding"] != binding for r in records)
        ):
            raise ValueError("Generation identity/coverage mismatch")
        result.update(status="in_progress", completed_images=len(records))
        if not score_path.exists():
            return result
        score = read_json(score_path)
        if score["binding"] != binding:
            raise ValueError("Score identity mismatch")
        if digest({k: v for k, v in score.items() if k != "score_sha256"}) != score.get(
            "score_sha256"
        ):
            raise ValueError("Score checksum mismatch")
        if (
            set(generated_ids) != set(by_id)
            or score["n_images"] != len(by_id)
            or digest(records) != score["generation_sha256"]
        ):
            raise ValueError("Completed score has missing/tampered generations")
        primary = score["primary_detection_metrics"]
        classes = protocol["config"]["classes"]
        selected_clients = {v["client"] for v in metadata.values()}
        if set(primary["per_client_population_weighted"]) != selected_clients:
            raise ValueError("Per-client score coverage mismatch")
        check_overall(score["population_weighted"], primary["population_weighted"], classes)
        check_overall(score["unweighted_sample"], primary["unweighted_observed_sample"], classes)
        for client, table in primary["per_client_population_weighted"].items():
            check_overall(score["per_client"][client], table, classes)
        metrics = {
            "population_weighted": checked_classes(primary["population_weighted"], classes),
            "unweighted_observed_sample": checked_classes(
                primary["unweighted_observed_sample"], classes
            ),
            "per_client_population_weighted": {
                c: checked_classes(m, classes)
                for c, m in primary["per_client_population_weighted"].items()
            },
            "image_level": image_summary(
                score, records, by_id, classes, sorted(selected_clients), metadata
            ),
            "macro_f1_population_weighted": score["population_weighted"]["macro_f1"],
            "macro_f1_failure_sensitivity_population_weighted": score[
                "failure_sensitivity_population_weighted"
            ]["macro_f1"],
            "matching": primary["matching"],
            "interpretation": score["interpretation"],
            "known_dependence": score.get("known_dependence"),
        }
        result.update(
            status="complete",
            metrics=metrics,
            score_sha256=score["score_sha256"],
            generation_sha256=score["generation_sha256"],
            binding=binding,
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result.update(status="integrity_error", metrics=None, error=str(exc))
    return result


def inspect_training(run, protocol, number):
    cfg = protocol["config"]
    epoch = cfg["local_epochs"]
    accum = cfg["grad_accum"]
    result = {}
    for client, ids in protocol["train_ids"].items():
        expected_rows = len(ids) * epoch
        expected_steps = math.ceil(len(ids) / accum) * epoch
        entry = {
            "status": "not_started",
            "committed_rows": 0,
            "expected_rows": expected_rows,
            "committed_steps": 0,
            "expected_steps": expected_steps,
            "metrics_from_checkpoint_sidecar": True,
        }
        path = run / f"round_{number:02d}" / f"{client}.json"
        if path.exists():
            try:
                saved = read_json(path)
                identity = saved["identity"]
                parent = global_metadata(run, protocol, number - 1)
                if (
                    parent is None
                    or identity["protocol_sha"] != protocol["sha256"]
                    or identity["round"] != number - 1
                    or identity["client"] != client
                    or identity["start_adapter_sha"] != parent["adapter_sha"]
                    or not path.with_suffix(".pt").is_file()
                ):
                    raise ValueError("Client checkpoint identity/file mismatch")
                cursor = finite(saved["cursor"], name="cursor")
                steps = finite(saved["steps"], name="steps")
                seconds = finite(saved["train_seconds"], name="train_seconds")
                if cursor > expected_rows or steps > expected_steps:
                    raise ValueError("Client counters exceed planned exposure")
                if (
                    cursor != int(cursor)
                    or steps != int(steps)
                    or cursor % len(ids) % accum != 0
                    and cursor % len(ids) != 0
                    or steps
                    != (cursor // len(ids)) * math.ceil(len(ids) / accum)
                    + math.ceil((cursor % len(ids)) / accum)
                ):
                    raise ValueError("Client progress is not a committed optimizer boundary")
                if saved["status"] not in ("training", "paused", "complete"):
                    raise ValueError("Unknown client checkpoint state")
                if saved["status"] == "complete":
                    if cursor != expected_rows or steps != expected_steps:
                        raise ValueError("Completed client has incomplete exposure")
                    tokens = cfg.get("expected_tokens", {}).get(client)
                    if tokens is not None and saved["supervised_tokens"] != tokens * epoch:
                        raise ValueError("Completed client token count mismatch")
                entry.update(
                    status=saved["status"],
                    committed_rows=int(cursor),
                    committed_steps=int(steps),
                    supervised_tokens=saved["supervised_tokens"],
                    recorded_client_training_wall_seconds=seconds,
                    committed_rows_per_recorded_second=ratio(cursor, seconds),
                    mean_objective=ratio(saved["loss_sum"], saved["loss_normalization_mass"]),
                    adapter_sha=saved["adapter_sha"],
                    identity=identity,
                )
            except (ValueError, KeyError, TypeError, OSError) as exc:
                entry.update(status="integrity_error", error=str(exc))
        result[client] = entry
    return result


def worker_wall_times(run):
    records = []
    for path in sorted((run / "runtime").glob("controller_*.json")):
        value = read_json(path)
        records.append(
            {k: value[k] for k in ("action", "round", "client", "returncode", "wall_seconds")}
        )
    return {
        "all_recorded_worker_attempt_seconds": sum(r["wall_seconds"] for r in records),
        "successful_worker_attempt_seconds": sum(
            r["wall_seconds"] for r in records if r["returncode"] == 0
        ),
        "attempts": records,
        "note": "Worker elapsed time includes model loading and I/O. Neither this nor client elapsed time is measured GPU-active time.",
    }


def build_report(run, repo, *, checked_at=None):
    run, repo = Path(run).resolve(), Path(repo).resolve()
    now = checked_at or datetime.now(timezone.utc)
    protocol = read_json(run / "protocol.json")
    if digest({k: v for k, v in protocol.items() if k != "sha256"}) != protocol["sha256"]:
        raise ValueError("Protocol checksum mismatch")
    for name, sha in protocol["source_hashes"].items():
        if file_sha(repo / name) != sha:
            raise ValueError(f"Frozen source changed: {name}")
    if file_sha(repo / protocol["config"]["pairs_path"]) != protocol["pairs_sha256"]:
        raise ValueError("Frozen pair metadata changed")
    metadata = selected_metadata(
        repo / protocol["config"]["pairs_path"], protocol["validation_selection"], "val"
    )
    rounds = []
    for number in range(protocol["config"]["rounds"] + 1):
        evaluation = inspect_evaluation(run, protocol, number, metadata)
        training = inspect_training(run, protocol, number) if number else {}
        complete = (
            bool(number)
            and evaluation["status"] == "complete"
            and all(c["status"] == "complete" for c in training.values())
        )
        if complete:
            try:
                state = global_metadata(run, protocol, number)
                if set(state["clients"]) != set(training) or set(state["weights"]) != set(training):
                    raise ValueError("Global aggregation client coverage mismatch")
                for client, entry in training.items():
                    weight = (
                        entry["committed_rows"]
                        if protocol["config"].get("aggregation_weighting", "tokens") == "examples"
                        else entry["supervised_tokens"]
                    )
                    if (
                        state["clients"][client]["adapter_sha"] != entry["adapter_sha"]
                        or state["clients"][client]["identity"] != entry["identity"]
                        or state["weights"][client] != weight
                    ):
                        raise ValueError(
                            "Global aggregation receipts differ from client checkpoints"
                        )
            except (ValueError, KeyError, TypeError, OSError) as exc:
                evaluation.update(status="integrity_error", metrics=None, error=str(exc))
                complete = False
        if evaluation["status"] == "complete" and number and not complete:
            evaluation.update(
                status="integrity_error",
                metrics=None,
                error="Round score exists before all clients are complete",
            )
        rounds.append(
            {
                "round": number,
                "role": "initial_baseline" if number == 0 else "training_round",
                "training": training,
                "evaluation": evaluation,
                "training_round_complete": complete,
            }
        )
    contiguous = 0
    for r in rounds[1:]:
        if not r["training_round_complete"]:
            break
        contiguous += 1
    for r in rounds[contiguous + 1 :]:
        if r["training_round_complete"]:
            r["evaluation"].update(
                status="integrity_error",
                metrics=None,
                error="Completed round has an incomplete earlier training round",
            )
            r["training_round_complete"] = False
    curve, changes = [], []
    for r in rounds:
        m = r["evaluation"]["metrics"]
        if m is None:
            continue
        for scope, table in [
            ("all", m["population_weighted"]),
            *m["per_client_population_weighted"].items(),
        ]:
            for code, metric in table.items():
                curve.append(
                    {
                        "round": r["round"],
                        "role": r["role"],
                        "scope": scope,
                        "weighting": "population_weighted",
                        "class": code,
                        **metric,
                    }
                )
        if r["round"] and rounds[r["round"] - 1]["evaluation"]["metrics"] is not None:
            previous = rounds[r["round"] - 1]["evaluation"]["metrics"]["population_weighted"]
            for code, metric in m["population_weighted"].items():
                if metric["assessable_recall"] and previous[code]["assessable_recall"]:
                    changes.append(
                        {
                            "round": r["round"],
                            "class": code,
                            "recall_change": metric["recall"] - previous[code]["recall"],
                            "f1_change": metric["f1"] - previous[code]["f1"],
                            "interpretation": "Descriptive difference only; no significance, early-stop or deployment decision.",
                        }
                    )
    final = None
    if "final_evaluation" in protocol:
        spec = protocol["final_evaluation"]
        if file_sha(repo / spec["path"]) != spec["sha256"]:
            raise ValueError("Frozen final-test metadata changed")
        final_metadata = selected_metadata(repo / spec["path"], spec["selection"], "eval")
        final = inspect_evaluation(
            run, protocol, protocol["config"]["rounds"], final_metadata, final=True
        )
        if final["status"] == "complete" and contiguous != protocol["config"]["rounds"]:
            final.update(
                status="integrity_error",
                metrics=None,
                error="Final test exists before complete training chain",
            )
    job = read_json(run / "JOB_STATUS.json") if (run / "JOB_STATUS.json").exists() else None
    if job and job.get("updated_at_utc"):
        age = (now - datetime.fromisoformat(job["updated_at_utc"])).total_seconds()
        job = {
            k: job.get(k)
            for k in ("status", "last_event", "updated_at_utc", "controller_pid", "wrapper_pid")
        }
        job.update(
            heartbeat_age_seconds=max(0, age),
            heartbeat_recent=age <= 120,
            live_process_independently_checked=False,
        )
        event = job.get("last_event") or {}
        if (
            job["status"] == "running"
            and job["heartbeat_recent"]
            and event.get("event") == "starting"
            and event.get("action") == "client"
        ):
            number, client = event.get("round"), event.get("client")
            if (
                isinstance(number, int)
                and 0 < number < len(rounds)
                and client in rounds[number]["training"]
            ):
                entry = rounds[number]["training"][client]
                if entry["status"] == "not_started":
                    entry.update(
                        status="worker_started_no_committed_checkpoint",
                        execution_evidence="Recent controller launch event; no saved optimizer progress yet",
                    )
    issues = [
        {
            "round": r["round"],
            "evaluation": r["evaluation"].get("error"),
            "clients": {c: v["error"] for c, v in r["training"].items() if "error" in v},
        }
        for r in rounds
        if r["evaluation"]["status"] == "integrity_error"
        or any(v["status"] == "integrity_error" for v in r["training"].values())
    ]
    if final and final["status"] == "integrity_error":
        issues.append({"final_test": final["error"]})
    return {
        "schema": "followup-progress-analysis/v1",
        "checked_at_utc": now.isoformat(),
        "run": str(run),
        "protocol_sha": protocol["sha256"],
        "purpose": protocol["purpose"],
        "planned_rounds": protocol["config"]["rounds"],
        "completed_training_rounds": contiguous,
        "initial_baseline_complete": rounds[0]["evaluation"]["status"] == "complete",
        "full_run_complete": contiguous == protocol["config"]["rounds"]
        and (final is None or final["status"] == "complete"),
        "research_scope_complete": False,
        "early_stopping": protocol["config"]["validation"]["early_stopping"],
        "select_best_checkpoint": protocol["config"]["validation"]["select_best_checkpoint"],
        "training_counts": {c: len(ids) for c, ids in protocol["train_ids"].items()},
        "rounds": rounds,
        "final_test": final,
        "learning_curve": curve,
        "descriptive_changes": changes,
        "worker_wall_times": worker_wall_times(run),
        "job_status_snapshot": job,
        "integrity_issues": issues,
        "verified": {
            "protocol_source_pair_hashes": True,
            "complete_score_generation_hashes": not issues,
            "tensor_values_loaded_or_verified": False,
            "inference_rerun": False,
        },
        "limits": [
            "Development evaluation of previously exposed sources; no external/field validation claim.",
            "Only complete bound evaluations enter the curve. Round 0 is the untrained baseline.",
            "Checkpoint counters are committed progress, not every in-flight image; throughput includes checkpoint I/O.",
            "Normal false alarms and failed responses are reported separately; neither alone is accuracy.",
            "This tool never stops training, picks a best model, or changes data/configuration.",
        ],
    }
