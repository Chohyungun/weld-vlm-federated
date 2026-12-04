"""Independent box matching and conditional paired image-sampling diagnostics.

No image pixels, model, inference, or live training state is modified here.
The frozen text parser is reused; the bbox matcher is independent (exact
binary-rational IoU and augmenting paths rather than the scorer's assignment).
Intervals concern the fixed saved models and sampled images, not retraining.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from followup_analysis.progress import digest, file_sha, inspect_evaluation, read_json


def exact_iou_candidate(left, right):
    """IoU >= 1/2 on the exact binary64 coordinates; no clipping/epsilon."""

    def box(raw):
        if len(raw) != 4:
            raise ValueError("Box needs four coordinates")
        values = [float(v) for v in raw]
        if (
            not all(math.isfinite(v) for v in values)
            or values[0] >= values[2]
            or values[1] >= values[3]
        ):
            raise ValueError("Invalid bbox geometry")
        return [Fraction(v) for v in values]

    ax, ay, az, aw = box(left)
    bx, by, bz, bw = box(right)
    dx, dy = min(az, bz) - max(ax, bx), min(aw, bw) - max(ay, by)
    intersection = dx * dy if dx > 0 and dy > 0 else Fraction(0)
    union = (az - ax) * (aw - ay) + (bz - bx) * (bw - by) - intersection
    return union > 0 and 2 * intersection >= union


def independent_match_count(gold, predictions):
    """Maximum-cardinality bipartite matching by independent augmenting paths."""
    edges = [
        [j for j, pred in enumerate(predictions) if exact_iou_candidate(truth, pred)]
        for truth in gold
    ]
    owner = {}

    def augment(gold_index, visited):
        for pred_index in edges[gold_index]:
            if pred_index in visited:
                continue
            visited.add(pred_index)
            if pred_index not in owner or augment(owner[pred_index], visited):
                owner[pred_index] = gold_index
                return True
        return False

    return sum(augment(index, set()) for index in range(len(gold)))


def stratum_for(row):
    codes = sorted({str(d["type"]) for d in row["skeleton"]["defects"]})
    return row["client"] + ":" + ("+".join(codes) if codes else "normal")


def audit_contract(selection, population):
    """Audit an image sample, never reinterpret its image weights as group weights."""
    by_id = {r["image_id"]: r for r in population}
    if len(by_id) != len(population):
        raise ValueError("Duplicate validation population IDs")
    selected = {s["image_id"]: s for s in selection}
    if len(selected) != len(selection) or not set(selected) <= set(by_id):
        raise ValueError("Invalid selection IDs")
    population_strata = Counter(stratum_for(r) for r in population)
    selected_strata = defaultdict(list)
    for image_id, s in selected.items():
        if s["stratum"] != stratum_for(by_id[image_id]):
            raise ValueError("Selection stratum differs from frozen gold/client metadata")
        selected_strata[s["stratum"]].append(image_id)
    strata = []
    for name, ids in sorted(selected_strata.items()):
        n, N = len(ids), population_strata[name]
        if any(selected[i]["sample"] != n or selected[i]["population"] != N for i in ids):
            raise ValueError("Selection sample/population counts differ from metadata")
        strata.append(
            {
                "stratum": name,
                "sample_images": n,
                "population_images": N,
                "weight_per_image": N / n,
                "census": n == N,
                "noncensus_singleton": n == 1 and N > 1,
            }
        )
    grouping = {}
    for key in ("provenance_group", "component_id"):
        members, group_strata = defaultdict(list), defaultdict(set)
        missing = 0
        for image_id in sorted(selected):
            group = by_id[image_id].get(key)
            if not group:
                missing += 1
                continue
            members[group].append(image_id)
            group_strata[group].add(selected[image_id]["stratum"])
        crossing = sorted(g for g, h in group_strata.items() if len(h) > 1)
        grouping[key] = {
            "selected_groups": len(members),
            "population_groups": len({r.get(key) for r in population if r.get(key)}),
            "missing_selected_group_ids": missing,
            "groups_with_multiple_selected_images": sum(len(v) > 1 for v in members.values()),
            "groups_crossing_selected_strata": len(crossing),
            "crossing_group_examples": crossing[:10],
            "largest_selected_group": max(map(len, members.values()), default=0),
        }
    return {
        "selection_unit": "image",
        "selection_rule": "deterministic fixed hash within client x exact gold class-set strata",
        "selected_images": len(selection),
        "full_validation_population_images": len(population),
        "covered_strata_population_images": sum(s["population_images"] for s in strata),
        "covered_strata": len(strata),
        "all_population_strata": len(population_strata),
        "omitted_population_strata": sorted(set(population_strata) - set(selected_strata)),
        "strata": strata,
        "groups": grouping,
        "group_interval_supported_by_sampling_contract": False,
        "group_interval_reason": "Selection was not a cluster sample; cluster inclusion probabilities/cluster strata were not registered, and groups can cross image strata.",
        "permitted_interval": "Exploratory paired stratified image-level conditional resampling, ignoring unresolved within-group dependence.",
        "not_included": [
            "Within-group correlation correction",
            "Retraining/seed variability",
            "External/field generalization",
            "Coverage validation",
            "Multiplicity-adjusted inference",
        ],
    }


def verify_hash_selection(selection, population, *, per_stratum, smoke=False):
    """Reproduce this clean run's frozen hash rank without calling its selector."""
    groups = defaultdict(list)
    for row in population:
        groups[stratum_for(row)].append(row["image_id"])
    expected = []
    for name, ids in sorted(groups.items()):
        chosen = sorted(
            ids, key=lambda i: hashlib.sha256(("followup-clean-val:" + i).encode()).hexdigest()
        )[:per_stratum]
        expected.extend(
            {"image_id": i, "stratum": name, "population": len(ids), "sample": len(chosen)}
            for i in chosen
        )
    if smoke:
        expected = expected[:6]
    if sorted(selection, key=lambda s: s["image_id"]) != sorted(
        expected, key=lambda s: s["image_id"]
    ):
        raise ValueError("Selection differs from independently reproduced frozen hash ranking")
    return {
        "passed": True,
        "hash_prefix": "followup-clean-val:",
        "per_stratum": per_stratum,
        "smoke_first_six_limit": smoke,
        "randomized_selection_inference_claimed": False,
    }


def recount(rows, generations, classes):
    """N x K x (TP,FP,FN); a failed record is empty predictions in the main rule."""
    from evaluation.adapters_v14 import reference_parse

    ids = sorted(rows)
    if set(ids) != set(generations):
        raise ValueError("Prediction/gold image identities differ")
    values = np.zeros((len(ids), len(classes), 3), dtype=np.int64)
    failed = np.zeros(len(ids), dtype=bool)
    decisions = []
    for n, image_id in enumerate(ids):
        parsed = reference_parse(
            generations[image_id]["text"], known_iso_codes=classes, scoring_iso_codes=classes
        )
        failed[n] = parsed.outcome != "ok"
        predictions = [] if failed[n] else parsed.kept
        truths = rows[image_id]["skeleton"]["defects"]
        if any(str(d["type"]) not in classes for d in truths):
            raise ValueError("Gold class outside frozen scoring scope")
        for k, code in enumerate(classes):
            gold = [d["bbox_px"] for d in truths if str(d["type"]) == code]
            pred = [d[1:] for d in predictions if d[0] == code]
            matched = independent_match_count(gold, pred)
            values[n, k] = matched, len(pred) - matched, len(gold) - matched
        decisions.append(
            {
                "image_id": image_id,
                "outcome": parsed.outcome,
                "reason": parsed.reason,
                "dropped_items": parsed.dropped,
                "valid_boxes": len(predictions),
            }
        )
    sensitivity = values.copy()
    sensitivity[failed, :, 1] += 1
    return {
        "image_ids": ids,
        "classes": list(classes),
        "main": values,
        "failure_penalty_sensitivity": sensitivity,
        "failed": failed,
        "decisions": decisions,
    }


def assert_saved_counts(table, score, selection, rows):
    by_id = {s["image_id"]: s for s in selection}
    weights = np.asarray(
        [by_id[i]["population"] / by_id[i]["sample"] for i in table["image_ids"]], dtype=float
    )
    primary = score["primary_detection_metrics"]
    maximum = 0.0

    def compare(totals, saved):
        nonlocal maximum
        for k, code in enumerate(table["classes"]):
            for d, name in enumerate(("tp", "fp", "fn")):
                expected = float(saved[code][name])
                got = float(totals[k, d])
                maximum = max(maximum, abs(expected - got))
                if not math.isclose(expected, got, rel_tol=1e-12, abs_tol=1e-9):
                    raise ValueError(
                        f"Independent matching differs: {code}/{name}: {got} != {expected}"
                    )
            for metric in ("recall", "f1"):
                if metric not in saved[code]:
                    continue
                value = float(metric_draws(totals[k], metric))
                expected = saved[code][metric]
                if (math.isnan(value) and expected is not None) or (
                    math.isfinite(value)
                    and (
                        expected is None
                        or not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)
                    )
                ):
                    raise ValueError(f"Independent metric differs: {code}/{metric}")

    compare(np.einsum("i,ikd->kd", weights, table["main"]), primary["population_weighted"])
    compare(table["main"].sum(axis=0), primary["unweighted_observed_sample"])
    for client, saved in primary["per_client_population_weighted"].items():
        mask = np.asarray([rows[i]["client"] == client for i in table["image_ids"]])
        compare(np.einsum("i,ikd->kd", weights[mask], table["main"][mask]), saved)
    compare(
        np.einsum("i,ikd->kd", weights, table["failure_penalty_sensitivity"]),
        score["failure_sensitivity_population_weighted"]["per_class_counts"],
    )
    return {
        "passed": True,
        "max_abs_count_difference": maximum,
        "matcher": "exact binary-rational IoU>=1/2 + independent augmenting-path maximum cardinality",
        "parser_reused": "frozen evaluation.adapters_v14.reference_parse",
        "checked": [
            "weighted counts",
            "observed unweighted counts",
            "client weighted counts",
            "registered failure-penalty counts",
        ],
    }


def rescaled_block(multiplicities, population):
    """Finite-population rescaled image weights for n-1 multinomial draws.

    w_i* = (N/n) [1 + sqrt(1-n/N) (n*m_i/(n-1)-1)].
    Stratum mass stays N. For a linear total, exact multinomial variance is
    N^2 (1-n/N) s^2/n, where s^2 uses n-1. This identity does not establish
    coverage for nonlinear recall/F1, correlated images, or hash selection.
    """
    m = np.asarray(multiplicities)
    if m.ndim != 2 or m.shape[1] < 2 or population < m.shape[1]:
        raise ValueError("Rescaled block requires N>=n>=2")
    n = m.shape[1]
    if (
        not np.issubdtype(m.dtype, np.integer)
        or (m < 0).any()
        or not np.all(m.sum(axis=1) == n - 1)
    ):
        raise ValueError("Resampling counts must be nonnegative integers summing to n-1")
    return (population / n) * (1 + math.sqrt(1 - n / population) * (n * m / (n - 1) - 1))


def paired_weights(selection, *, n_resamples=1000, seed=20261204):
    if not 1 <= n_resamples <= 2000 or not isinstance(n_resamples, int):
        raise ValueError("Use between 1 and 2000 resamples")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Nonnegative integer seed required")
    ordered = sorted(selection, key=lambda s: s["image_id"])
    if len({s["image_id"] for s in ordered}) != len(ordered):
        raise ValueError("Duplicate selection IDs")
    groups = defaultdict(list)
    for index, s in enumerate(ordered):
        groups[s["stratum"]].append(index)
    base = np.asarray([s["population"] / s["sample"] for s in ordered], dtype=float)
    weights = np.broadcast_to(base, (n_resamples, len(ordered))).copy()
    rng = np.random.default_rng(seed)
    unsupported = []
    for name, indices in sorted(groups.items()):
        n = len(indices)
        N = ordered[indices[0]]["population"]
        if (
            any(ordered[i]["sample"] != n or ordered[i]["population"] != N for i in indices)
            or N < n
        ):
            raise ValueError("Inconsistent stratum design")
        if n == N:
            continue  # Census stratum: no finite-population image sampling error.
        if n == 1:
            unsupported.append(name)
            continue  # Placeholder weights; affected intervals are withheld below.
        m = rng.multinomial(n - 1, np.full(n, 1 / n), size=n_resamples)
        weights[:, indices] = rescaled_block(m, N)
        if not np.allclose(weights[:, indices].sum(axis=1), N, rtol=1e-12, atol=1e-10):
            raise AssertionError("Stratum population mass changed")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise AssertionError("Invalid resampling weights")
    sha = hashlib.sha256(np.ascontiguousarray(weights, dtype="<f8").tobytes()).hexdigest()
    return {
        "image_ids": [s["image_id"] for s in ordered],
        "base": base,
        "draws": weights,
        "unsupported_noncensus_singleton_strata": unsupported,
        "sha256": sha,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def metric_draws(totals, metric):
    if metric not in ("recall", "f1"):
        raise ValueError("Unknown metric")
    a, b, c = (totals[..., i] for i in range(3))
    support = a + c
    denominator = support if metric == "recall" else 2 * a + b + c
    numerator = a if metric == "recall" else 2 * a
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def interval_summary(draws, point, *, reasons=(), paired_identical=False):
    finite = np.asarray(draws)[np.isfinite(draws)]
    result = {
        "point": float(point) if math.isfinite(float(point)) else None,
        "nominal_level": 0.95,
        "resamples": len(draws),
        "defined_resamples": len(finite),
        "undefined_resamples": len(draws) - len(finite),
        "conditional_percentile_interval": None,
        "coverage_validated": False,
        "training_variation_included": False,
    }
    if result["point"] is None:
        result.update(
            status="undefined_zero_denominator",
            reasons=["The metric denominator is zero in this client/class scope"],
        )
    elif reasons:
        result.update(status="interval_withheld", reasons=list(reasons))
    elif len(finite) != len(draws):
        result.update(
            status="interval_withheld",
            reasons=[
                "At least one resample has an undefined denominator; draws were not silently discarded"
            ],
        )
    else:
        bounds = np.quantile(finite, [0.025, 0.975], method="linear").tolist()
        degenerate = bounds[0] == bounds[1]
        result.update(
            conditional_percentile_interval=bounds,
            status="paired_identical_empirical_zero"
            if paired_identical
            else (
                "degenerate_empirical_distribution"
                if degenerate
                else "conditional_image_resampling"
            ),
            degenerate=degenerate,
        )
        if degenerate:
            result["warning"] = (
                "Zero width describes these observed outcomes only; it does not rule out unseen errors or establish population certainty."
            )
    return result


def summarize_models(tables, rows, selection, *, n_resamples=1000, seed=20261204):
    sample = paired_weights(selection, n_resamples=n_resamples, seed=seed)
    ids = sample["image_ids"]
    clients = sorted({row["client"] for row in rows.values()})
    first = next(iter(tables.values()))
    for table in tables.values():
        if table["image_ids"] != ids or table["classes"] != first["classes"]:
            raise ValueError("Paired tables differ in image/class ordering")
        if not np.array_equal(
            table["main"][..., 0] + table["main"][..., 2],
            first["main"][..., 0] + first["main"][..., 2],
        ):
            raise ValueError("Paired tables do not share identical gold support")
    scopes = {"all": np.ones(len(ids), dtype=bool)}
    scopes.update({c: np.asarray([rows[i]["client"] == c for i in ids]) for c in clients})
    models, cached = {}, {}
    for number, table in sorted(tables.items()):
        models[number] = {}
        cached[number] = {}
        for variant in ("main", "failure_penalty_sensitivity"):
            models[number][variant] = {}
            cached[number][variant] = {}
            for scope, mask in scopes.items():
                reasons = [
                    "Noncensus stratum has only one sampled image: " + h
                    for h in sample["unsupported_noncensus_singleton_strata"]
                    if scope == "all" or h.split(":", 1)[0] == scope
                ]
                counts = np.einsum("i,ikd->kd", sample["base"][mask], table[variant][mask])
                draws = np.einsum("bi,ikd->bkd", sample["draws"][:, mask], table[variant][mask])
                cached[number][variant][scope] = (counts, draws, reasons)
                per_class = {}
                for k, code in enumerate(table["classes"]):
                    a, b, c = counts[k]
                    per_class[code] = {
                        "tp": float(a),
                        "fp": float(b),
                        "fn": float(c),
                        "support_boxes_population_weighted": float(a + c),
                        "support_images_observed": int(
                            ((table["main"][mask, k, 0] + table["main"][mask, k, 2]) > 0).sum()
                        ),
                        "precision": float(a / (a + b)) if a + b else None,
                        "raw_count_f1": float(2 * a / (2 * a + b + c)) if 2 * a + b + c else None,
                    }
                    class_reasons = reasons + (
                        [
                            "No gold support: F1 point is retained by its formula, but its detection-performance interval is withheld."
                        ]
                        if a + c == 0
                        else []
                    )
                    per_class[code]["no_gold_support"] = bool(a + c == 0)
                    for metric in ("recall", "f1"):
                        per_class[code][metric] = interval_summary(
                            metric_draws(draws[:, k], metric),
                            metric_draws(counts[k], metric),
                            reasons=class_reasons,
                        )
                models[number][variant][scope] = per_class
    contrasts = []
    for earlier, later in combinations(sorted(tables), 2):
        variants = {}
        for variant in ("main", "failure_penalty_sensitivity"):
            variants[variant] = {}
            for scope in scopes:
                a, ad, reasons = cached[earlier][variant][scope]
                b, bd, _ = cached[later][variant][scope]
                equal = np.array_equal(
                    tables[earlier][variant][scopes[scope]], tables[later][variant][scopes[scope]]
                )
                variants[variant][scope] = {}
                for k, code in enumerate(first["classes"]):
                    variants[variant][scope][code] = {}
                    class_reasons = reasons + (
                        [
                            "No gold support in the paired class scope; F1 point differences remain, intervals are withheld."
                        ]
                        if a[k, 0] + a[k, 2] == 0
                        else []
                    )
                    for metric in ("recall", "f1"):
                        delta = metric_draws(b[k], metric) - metric_draws(a[k], metric)
                        delta_draws = metric_draws(bd[:, k], metric) - metric_draws(
                            ad[:, k], metric
                        )
                        variants[variant][scope][code][metric] = interval_summary(
                            delta_draws, delta, reasons=class_reasons, paired_identical=equal
                        )
        contrasts.append(
            {
                "earlier_round": earlier,
                "later_round": later,
                "direction": "later minus earlier",
                "paired_image_weight_draws": True,
                "variants": variants,
            }
        )
    return {
        "models": models,
        "paired_contrasts": contrasts,
        "resampling": {k: v for k, v in sample.items() if k not in ("base", "draws", "image_ids")},
        "interval_method": {
            "label": "conditional paired stratified image resampling with finite-population rescaling",
            "formula": "w_i*=(N_h/n_h)[1+sqrt(1-n_h/N_h)(n_h*m_i/(n_h-1)-1)], m~Multinomial(n_h-1,1/n_h)",
            "census": "Fixed weights when n_h=N_h; those finite strata are fully observed.",
            "noncensus_n1": "Affected intervals withheld; point estimates remain.",
            "undefined_class": "Recall uses TP+FN; F1 uses 2TP+FP+FN. Only zero denominators make points undefined. With no gold support, F1=0 remains when FP>0, but its performance interval is withheld.",
            "paired": "One weight matrix, aligned by sorted image IDs, is shared by all rounds and variants.",
            "guarantees": "No population coverage, group-correlation correction, multiplicity control or retraining-variation claim.",
        },
    }


def build_uncertainty_report(run, repo, rounds, *, n_resamples=1000, seed=20261204):
    run, repo = Path(run).resolve(), Path(repo).resolve()
    if len(set(rounds)) != len(rounds) or not rounds:
        raise ValueError("Specify distinct completed rounds")
    protocol = read_json(run / "protocol.json")
    if digest({k: v for k, v in protocol.items() if k != "sha256"}) != protocol["sha256"]:
        raise ValueError("Protocol checksum mismatch")
    if (
        protocol["config"]["validation"]["selection"]
        != "fixed_exact_class_set_x_client_sha256_strata"
        or protocol["config"]["coord_space"] != "ABS_ORIG"
    ):
        raise ValueError(
            "This audit supports only the frozen clean image-stratified ABS_ORIG contract"
        )
    for path, sha in protocol["source_hashes"].items():
        if file_sha(repo / path) != sha:
            raise ValueError(f"Frozen source changed: {path}")
    path = repo / protocol["config"]["pairs_path"]
    if file_sha(path) != protocol["pairs_sha256"]:
        raise ValueError("Frozen pair metadata changed")
    population = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] == "val":
                population.append(
                    {
                        k: row[k]
                        for k in (
                            "image_id",
                            "client",
                            "skeleton",
                            "provenance_group",
                            "component_id",
                        )
                    }
                )
    selection = protocol["validation_selection"]
    selected_ids = {s["image_id"] for s in selection}
    contract = audit_contract(selection, population)
    contract["independent_selection_verification"] = verify_hash_selection(
        selection,
        population,
        per_stratum=protocol["config"]["validation"]["per_client_defect_normal_stratum"],
        smoke=protocol["purpose"] == "actual_gpu_smoke_not_research_result",
    )
    rows = {r["image_id"]: r for r in population if r["image_id"] in selected_ids}
    metadata = {
        i: {"client": r["client"], "normal": not r["skeleton"]["defects"]} for i, r in rows.items()
    }
    tables, verification = {}, {}
    with threadpool_limits(limits=1):
        for number in sorted(rounds):
            if not 0 <= number <= protocol["config"]["rounds"]:
                raise ValueError("Requested round outside protocol")
            checked = inspect_evaluation(run, protocol, number, metadata)
            if checked["status"] != "complete":
                raise ValueError(
                    f"Round {number} not a verified complete evaluation: {checked['status']}"
                )
            folder = run / "validation" / f"round_{number:02d}"
            generations = {
                g["generation"]["image_id"]: g["generation"]
                for g in map(read_json, sorted(folder.glob("generation_*.json")))
            }
            table = recount(rows, generations, protocol["config"]["classes"])
            verified = assert_saved_counts(table, read_json(folder / "score.json"), selection, rows)
            verified.update(
                score_sha256=checked["score_sha256"],
                generation_sha256=checked["generation_sha256"],
                checkpoint_binding=checked["binding"],
                failed_records=int(table["failed"].sum()),
                parsed_valid_boxes=sum(d["valid_boxes"] for d in table["decisions"]),
                count_table_sha256=hashlib.sha256(
                    table["main"].astype("<i8").tobytes()
                ).hexdigest(),
            )
            tables[number] = table
            verification[number] = verified
        summary = summarize_models(tables, rows, selection, n_resamples=n_resamples, seed=seed)
        pools = threadpool_info()
    return {
        "schema": "followup-independent-uncertainty/v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "run": str(run),
        "protocol_sha": protocol["sha256"],
        "purpose": protocol["purpose"],
        "rounds": sorted(rounds),
        "data_contract": contract,
        "independent_count_verification": verification,
        "evaluation_role_by_round": {
            number: "initial_pretraining_baseline"
            if number == 0
            else "stored_global_round_validation"
            for number in sorted(rounds)
        },
        "training_round_completion_certified_here": False,
        "checkpoint_tensors_loaded_or_verified_here": False,
        **summary,
        "numpy_version": np.__version__,
        "thread_pools_during_analysis": pools,
        "group_confidence_intervals_produced": False,
        "retraining_variation_estimated": False,
        "coverage_study_performed": False,
        "multiple_comparison_control": False,
        "scope_items_f16_f22_complete": False,
        "gpu_used": False,
        "image_pixels_read": False,
        "interpretation": "Post-hoc diagnostic of fixed saved models on a previously exposed development sample; conditional image intervals are not validated group/population confidence intervals.",
    }
