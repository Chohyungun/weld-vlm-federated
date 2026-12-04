"""Score saved generations and resume a partially completed validation round."""

from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from fl.followup import digest_json, save_json


def select_validation(rows, per_stratum):
    groups = {}
    for row in rows:
        if row["split"] != "val":
            raise ValueError("Development validation cannot read test rows")
        key = row["client"] + (":defect" if row["skeleton"]["defects"] else ":normal")
        groups.setdefault(key, []).append(row)
    selected = []
    for key, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda r: digest_json(["followup-val-v1", r["image_id"]]))
        chosen = ordered[:per_stratum]
        selected.extend(
            {
                "image_id": r["image_id"],
                "stratum": key,
                "population": len(group),
                "sample": len(chosen),
            }
            for r in chosen
        )
    return selected


def detection_breakdown(table, weights=None):
    tp, fp, fn = table.totals(weights)
    result = {}
    for n, code in enumerate(table.classes):
        a, b, c = map(float, (tp[n], fp[n], fn[n]))
        support = a + c
        result[code] = {
            "tp": a,
            "fp": b,
            "fn": c,
            "support_boxes": support,
            "support_images_sample": int(((table.tp[:, n] + table.fn[:, n]) > 0).sum()),
            "precision": a / (a + b) if a + b else None,
            "recall": a / support if support else None,
            "miss_rate": c / support if support else None,
            "f1": 2 * a / (2 * a + b + c) if 2 * a + b + c else None,
            "assessable_recall": bool(support),
        }
    return result


def validation_scores(rows, generations, selected, classes):
    from evaluation.adapters_v14 import reference_parse
    from evaluation.metrics.box_f1 import build_counts, score_m1, sensitivity_counts

    expected = {r["image_id"] for r in rows}
    if len(generations) != len(expected) or {g["image_id"] for g in generations} != expected:
        raise ValueError("Missing or duplicate validation generations")
    pred, failures, decisions = {}, [], []
    for g in generations:
        parsed = reference_parse(g["text"], known_iso_codes=classes, scoring_iso_codes=classes)
        pred[g["image_id"]] = [(x[0], x[1:]) for x in parsed.kept]
        if parsed.outcome != "ok":
            failures.append({"image_id": g["image_id"], "reason": parsed.reason})
        decisions.append(
            {
                "image_id": g["image_id"],
                "outcome": parsed.outcome,
                "reason": parsed.reason,
                "dropped_items": parsed.dropped,
                "clause_errors": list(parsed.clause_error),
            }
        )
    gold = {
        r["image_id"]: [(str(d["type"]), d["bbox_px"]) for d in r["skeleton"]["defects"]]
        for r in rows
    }
    table = build_counts(pred, gold, classes)
    weight_by_id = {s["image_id"]: s["population"] / s["sample"] for s in selected}
    weights = np.asarray([weight_by_id[i] for i in table.image_ids])
    sensitive = sensitivity_counts(
        table,
        gold_codes={i: {c for c, _ in v} for i, v in gold.items()},
        failed_image_ids=[f["image_id"] for f in failures],
    )
    per_client = {}
    per_client_detection = {}
    for client in sorted({r["client"] for r in rows}):
        ids = {r["image_id"] for r in rows if r["client"] == client}
        sub = build_counts(
            {k: v for k, v in pred.items() if k in ids},
            {k: v for k, v in gold.items() if k in ids},
            classes,
        )
        client_weights = np.asarray([weight_by_id[i] for i in sub.image_ids])
        per_client[client] = asdict(score_m1(sub, client_weights))
        per_client_detection[client] = detection_breakdown(sub, client_weights)
    normal = np.asarray([not gold[i] for i in table.image_ids])
    normal_mass = float(weights[normal].sum())
    normal_fp = float((weights * (table.fp.sum(axis=1) > 0) * normal).sum())
    normal_fail = float(
        sum(weight_by_id[f["image_id"]] for f in failures if not gold[f["image_id"]])
    )
    image_level = {
        "normal_images_sample": int(normal.sum()),
        "normal_population_weight": normal_mass,
        "normal_false_positive_image_rate": normal_fp / normal_mass if normal_mass else None,
        "normal_failed_response_rate": normal_fail / normal_mass if normal_mass else None,
        "note": "Parse failures reported separately; no-box failure is not evidence of a correct normal decision.",
    }
    return {
        "primary_detection_metrics": {
            "priority": ["per_class_recall", "per_class_f1", "per_class_fn"],
            "matching": "same class, one-to-one bbox matching, IoU >= 0.5",
            "population_weighted": detection_breakdown(table, weights),
            "unweighted_observed_sample": detection_breakdown(table),
            "per_client_population_weighted": per_client_detection,
            "deployment_acceptance_thresholds": None,
            "note": "Accuracy is not the primary outcome. Recall/F1 gains must be read with precision, false alarms, class support and failures.",
        },
        "image_level": image_level,
        "population_weighted": asdict(score_m1(table, weights)),
        "failure_sensitivity_population_weighted": asdict(score_m1(sensitive, weights)),
        "unweighted_sample": asdict(score_m1(table)),
        "per_client": per_client,
        "parse_failures": failures,
        "parse_decisions": decisions,
        "n_images": len(rows),
        "n_length_or_other": sum(g["stop"] != "eos" for g in generations),
        "interpretation": "Fixed development-validation sample, not final held-out test or old main-study score.",
        "known_dependence": "Existing train+val preprocessing and near-duplicate limitations remain; separate clean-split study required.",
    }


def validation_binding(protocol, state):
    return {
        "protocol_sha": protocol["sha256"],
        "adapter_sha": state["adapter_sha"],
        "round": state["round"],
        "selection_sha": digest_json(protocol["validation_selection"]),
    }


def read_validation_cache(folder, binding, expected_ids):
    folder = Path(folder)
    score_path = folder / "score.json"
    if not score_path.exists():
        return None
    result = json.loads(score_path.read_text(encoding="utf-8"))
    if result["binding"] != binding:
        raise ValueError("Validation score identity mismatch")
    if digest_json({k: v for k, v in result.items() if k != "score_sha256"}) != result.get(
        "score_sha256"
    ):
        raise ValueError("Validation score checksum mismatch")
    generations = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("generation_*.json"))
    ]
    if (
        len(generations) != len(expected_ids)
        or {g["generation"]["image_id"] for g in generations} != set(expected_ids)
        or any(g["binding"] != binding for g in generations)
    ):
        raise ValueError("Validation generation identity mismatch")
    if digest_json(generations) != result["generation_sha256"]:
        raise ValueError("Validation generation checksum mismatch")
    return result


def validate_round(
    backend, rows, selected, global_state, protocol, *, folder, repo, stop_requested=lambda: False
):
    cfg = protocol["config"]
    selected_ids = {s["image_id"] for s in selected}
    chosen = [r for r in rows if r["image_id"] in selected_ids]
    if len(chosen) != len(selected):
        raise ValueError("Validation selection mismatch")
    binding = validation_binding(protocol, global_state)
    folder = Path(folder)
    score_path = folder / "score.json"
    result = read_validation_cache(folder, binding, selected_ids)
    if result is not None:
        return result
    backend.inject(global_state["adapter"])
    generations = []
    for index, row in enumerate(chosen):
        if stop_requested():
            raise InterruptedError("Stopped between validation images")
        path = folder / f"generation_{index:04d}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["binding"] != binding or record["generation"]["image_id"] != row["image_id"]:
                raise ValueError("Validation generation identity mismatch")
            generated = record["generation"]
        else:
            generated = backend.generate(row)
            save_json(path, {"binding": binding, "generation": generated}, repo=repo)
        generations.append(generated)
        print(
            json.dumps(
                {
                    "event": "validation",
                    "round": global_state["round"],
                    "images": index + 1,
                    "total": len(chosen),
                }
            ),
            flush=True,
        )
    result = {
        "binding": binding,
        **validation_scores(chosen, generations, selected, cfg["classes"]),
    }
    if "known_dependence" in cfg.get("validation", {}):
        result["known_dependence"] = cfg["validation"]["known_dependence"]
    if cfg.get("validation", {}).get("evaluation_role"):
        result["interpretation"] = cfg["validation"]["evaluation_role"]
    result["generation_sha256"] = digest_json(
        [{"binding": binding, "generation": g} for g in generations]
    )
    result["score_sha256"] = digest_json(result)
    save_json(score_path, result, repo=repo)
    return result
