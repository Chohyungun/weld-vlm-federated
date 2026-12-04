"""CPU-only, deterministic development-validation case selection for later XAI.

Gold annotations are used only to select audit cases, never as a model target.
This private queue is not served by the inspection API and contains no gold boxes.
"""

import hashlib
import json
from collections import Counter, defaultdict

from evaluation.adapters_v14 import reference_parse
from evaluation.metrics.box_f1 import build_counts
from inspection.evidence import CLASSES, prediction_evidence
from inspection.server import digest, file_sha


SCHEMA = "followup-xai-queue/v1"
CATEGORIES = ("parse_failure", "FN", "FP", "TP", "empty_normal")


def prepare_queue(store, number, *, per_bucket=1, max_cases=18, targets_per_case=2):
    if not all(type(v) is int and v > 0 for v in (per_bucket, max_cases, targets_per_case)):
        raise ValueError("Selection limits must be positive integers")
    # Freeze validation and scoring code too; queue creation never rewrites it.
    from inspection import server

    for name, expected in store.protocol.get("source_hashes", {}).items():
        if file_sha(server.ROOT / name) != expected:
            raise ValueError("Frozen source changed")
    completed = store.round_results()
    planned = store.protocol.get("config", {}).get("rounds")
    if number == "final":
        number = planned
    elif number == "latest":
        number = max(completed, default=None)
    if number is not None and (type(number) is not int or number < 0):
        raise ValueError("Invalid requested round")
    settings = {
        "per_bucket": per_bucket,
        "max_cases": max_cases,
        "targets_per_case": targets_per_case,
    }
    queue = {
        "schema": SCHEMA,
        "run": str(store.run.resolve()),
        "requested_round": number,
        "planned_rounds": planned,
        "protocol_sha": store.protocol["sha256"],
        "pairs_sha256": store.protocol["pairs_sha256"],
        "settings": settings,
        "selection_rule": "category x class x client x material; SHA256(image_id) order; interleaved categories and round-robin buckets; fixed caps",
        "case_labels": "Image-level audit counts, not labels for the selected Grad-CAM target.",
        "scope": "completed development-validation only; no final-test selection or new scoring artifact",
        "tool_sha256": {
            name: file_sha(server.ROOT / name)
            for name in (
                "inspection/xai_queue.py",
                "scripts/explain_followup_gradcam.py",
                "followup_xai/gradcam.py",
            )
        },
        "expert_reviewed": False,
        "actual_gradcam_generated_by_planner": False,
    }
    if number not in completed:
        queue.update(
            status="awaiting_completed_round",
            available_rounds=sorted(completed),
            cases=[],
            tasks=[],
        )
        queue["queue_sha256"] = digest(queue)
        return queue
    results = completed[number]
    score = json.loads(
        (store.run / "validation" / f"round_{number:02d}" / "score.json").read_text(
            encoding="utf-8"
        )
    )
    classes = tuple(store.protocol.get("config", {}).get("classes", CLASSES))
    predicted = {}
    gold = {}
    parsed = {}
    for iid, result in results.items():
        parsed[iid] = reference_parse(
            result["generation"]["text"], known_iso_codes=classes, scoring_iso_codes=classes
        )
        predicted[iid] = [(p[0], p[1:]) for p in parsed[iid].kept]
        gold[iid] = [(str(d["type"]), d["bbox_px"]) for d in store.rows[iid]["skeleton"]["defects"]]
    table = build_counts(predicted, gold, classes)
    observed = {
        c: {k: int(getattr(table, k)[:, j].sum()) for k in ("tp", "fp", "fn")}
        for j, c in enumerate(classes)
    }
    expected = score["primary_detection_metrics"]["unweighted_observed_sample"]
    if any(observed[c][k] != expected[c][k] for c in classes for k in ("tp", "fp", "fn")):
        raise ValueError("Case counts differ from saved validation score")
    summaries = {}
    buckets = defaultdict(list)
    for i, iid in enumerate(table.image_ids):
        counts = {k: int(getattr(table, k)[i].sum()) for k in ("tp", "fp", "fn")}
        categories = [k.upper() for k, v in counts.items() if v]
        if parsed[iid].outcome != "ok":
            categories.insert(0, "parse_failure")
        if not gold[iid] and not predicted[iid] and parsed[iid].outcome == "ok":
            categories.append("empty_normal")
        row = store.rows[iid]
        summaries[iid] = {
            "image_id": iid,
            "client": row["client"],
            "material": row["material"],
            "categories": categories,
            "counts": counts,
            "parse_outcome": parsed[iid].outcome,
            "per_class": {
                c: {k: int(getattr(table, k)[i, j]) for k in ("tp", "fp", "fn")}
                for j, c in enumerate(classes)
            },
        }
        for category in categories:
            codes = (
                [c for c in classes if summaries[iid]["per_class"][c][category.lower()]]
                if category in ("TP", "FP", "FN")
                else ["*"]
            )
            for code in codes:
                buckets[(category, code, row["client"], row["material"])].append(iid)
    rank = lambda iid: (hashlib.sha256(iid.encode()).hexdigest(), iid)
    by_category = {
        category: sorted(k for k in buckets if k[0] == category) for category in CATEGORIES
    }
    keys = [
        by_category[category][i]
        for i in range(max(map(len, by_category.values()), default=0))
        for category in CATEGORIES
        if i < len(by_category[category])
    ]
    for key in keys:
        buckets[key].sort(key=rank)
    selected = []
    for depth in range(per_bucket):
        for key in keys:
            if depth < len(buckets[key]) and buckets[key][depth] not in selected:
                selected.append(buckets[key][depth])
                if len(selected) == max_cases:
                    break
        if len(selected) == max_cases:
            break
    cases = []
    tasks = []
    from followup_xai.gradcam import prediction_target

    for iid in selected:
        row = store.rows[iid]
        result = results[iid]
        text = result["generation"]["text"]
        evidence = prediction_evidence(text, row, server.ROOT / "corpus/rules/limits_v2_pilot.csv")
        candidates = [b["defect_index"] for b in evidence["boxes"]]
        if evidence["empty_defects_output"]:
            candidates = [None]
        targets = []
        errors = []
        for index in candidates:
            try:
                target, _ = prediction_target(text, index, row["width_px"], row["height_px"])
                targets.append(target)
            except (ValueError, IndexError, TypeError):
                errors.append("ambiguous_or_unsupported_raw_target")
        input_path = (server.ROOT / row["image_path"]).resolve()
        if file_sha(input_path) != store.image_hashes[iid]:
            raise ValueError("Selected input changed")
        identity = {
            "image_id": iid,
            "row_sha256": digest(row),
            "input_sha256": store.image_hashes[iid],
            "prediction_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        targets = targets[:targets_per_case]
        maps, rejected = store.gradcam(iid, result, evidence)
        states = {digest(record["target"]): record["status"] for record in maps}
        target_states = [
            {"target": target, "status": states.get(digest(target), "not_generated")}
            for target in targets
        ]
        cases.append(
            {
                **summaries[iid],
                **identity,
                "targets": targets,
                "explanation_state": "targets_listed" if targets else "target_unavailable",
                "target_states": target_states,
                "rejected_reports": rejected,
                "unavailable_reason": None
                if targets
                else "No supported unambiguous predicted code or raw empty list.",
                "target_parse_errors": errors,
                "FN_note": "Existing predicted output only; never a heatmap of an ungenerated missed defect."
                if summaries[iid]["counts"]["fn"]
                else None,
            }
        )
        tasks.extend({**identity, "target": target} for target in targets)
    category_counts = Counter(
        category for case in summaries.values() for category in case["categories"]
    )
    queue.update(
        status="prepared_not_executed",
        binding=score["binding"],
        score_sha256=score["score_sha256"],
        generation_sha256=score["generation_sha256"],
        observed_counts=observed,
        case_population=len(summaries),
        category_counts={c: category_counts[c] for c in CATEGORIES},
        absent_categories=[c for c in CATEGORIES if not category_counts[c]],
        bucket_coverage=[
            {
                "category": k[0],
                "class": k[1],
                "client": k[2],
                "material": k[3],
                "eligible": len(buckets[k]),
                "selected": sum(i in selected for i in buckets[k]),
            }
            for k in keys
        ],
        cases=cases,
        tasks=tasks,
    )
    queue["queue_sha256"] = digest(queue)
    return queue


def verify_queue(queue, store):
    if queue.get("schema") != SCHEMA or digest(
        {k: v for k, v in queue.items() if k != "queue_sha256"}
    ) != queue.get("queue_sha256"):
        raise ValueError("XAI queue checksum mismatch")
    if queue.get("status") != "prepared_not_executed":
        raise ValueError("Requested round is not ready")
    fresh = prepare_queue(store, queue["requested_round"], **queue["settings"])
    if fresh != queue:
        raise ValueError("XAI queue no longer matches model, rows or responses; prepare again")
    return queue["tasks"]


def require_completed_training(store):
    """Queue execution requires full completion, even if a paused job has no PID."""
    path = store.run / "progress.json"
    if not path.exists():
        raise ValueError("XAI queue execution is deferred: training completion receipt is missing")
    progress = json.loads(path.read_text(encoding="utf-8"))
    planned = store.protocol["config"]["rounds"]
    if (
        progress.get("protocol_sha") != store.protocol["sha256"]
        or progress.get("status") != "complete"
        or progress.get("completed_rounds") != planned
        or progress.get("planned_rounds") != planned
        or (
            "final_evaluation" in store.protocol and progress.get("final_test_complete") is not True
        )
    ):
        raise ValueError(
            "XAI queue execution is deferred until training and registered final evaluation complete"
        )
