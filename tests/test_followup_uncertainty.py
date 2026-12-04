"""Fault/boundary fixtures for independent matching and conditional intervals."""

import json
from copy import deepcopy
from itertools import permutations, product

import numpy as np
import pytest

from evaluation.metrics.box_f1 import is_candidate, max_matching
from followup_analysis.uncertainty import (
    assert_saved_counts,
    audit_contract,
    exact_iou_candidate,
    independent_match_count,
    interval_summary,
    metric_draws,
    paired_weights,
    recount,
    rescaled_block,
    summarize_models,
    verify_hash_selection,
)
from vlm.followup_runtime import validation_scores


def row(image_id, client="C1", boxes=None, group="g1"):
    return {
        "image_id": image_id,
        "client": client,
        "skeleton": {"defects": boxes or []},
        "provenance_group": group,
        "component_id": group,
    }


def defect(code="100", bbox=None):
    return {"type": code, "bbox_px": bbox or [0, 0, 10, 10]}


def response(image_id, boxes=(), *, raw=None):
    payload = {
        "defects": [{"iso_code": code, "bbox_2d": bbox} for code, bbox in boxes],
        "verdict": "판정불가",
        "cited_clauses": [],
    }
    return {
        "image_id": image_id,
        "text": raw if raw is not None else json.dumps(payload),
        "stop": "eos",
        "n_new_tokens": 1,
        "seconds": 0.1,
    }


def selection(ids, *, N=6, stratum="C1:100"):
    return [{"image_id": i, "stratum": stratum, "sample": len(ids), "population": N} for i in ids]


def models():
    rows = {i: row(i, boxes=[defect()]) for i in ("a", "b", "c")}
    generations = {
        "a": response("a", [("100", [0, 0, 10, 10])]),
        "b": response("b"),
        "c": response("c", [("100", [20, 0, 30, 10])]),
    }
    return rows, generations, selection(list(rows))


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ([[0, 0, 10, 10], [4, 0, 14, 10]], [[2, 0, 12, 10], [0, 0, 10, 10]], 2),
        ([[0, 0, 10, 10]] * 2, [[0, 0, 10, 10]] * 3, 2),
        ([[0, 0, 2, 1]], [[0, 0, 1, 1]], 1),
        ([[0, 0, 0.3, 0.1]], [[0.1, 0, 0.4, 0.1]], 0),
        ([[0, 0, 10, 10]], [[-10, 0, 10, 10]], 1),
        ([[0, 0, 10, 10]], [[-11, 0, 10, 10]], 0),
        ([], [[0, 0, 10, 10]], 0),
    ],
)
def test_independent_matching_same_estimand_including_ties(gold, pred, expected):
    # Non-greedy graph, tie cardinality, binary64 threshold and no clipping.
    for g in permutations(gold):
        for p in permutations(pred):
            assert independent_match_count(g, p) == expected
            assert max_matching(g, p)[0] == expected
    for g in gold:
        for p in pred:
            assert exact_iou_candidate(g, p) == is_candidate(g, p)[0]


def test_invalid_geometry_is_not_silently_matched():
    with pytest.raises(ValueError, match="geometry"):
        exact_iou_candidate([0, 0, 0, 1], [0, 0, 1, 1])


def test_class_separation_failure_and_saved_formula_agree():
    rows = {
        i: row(i, boxes=[defect()] if i != "normal_failure" else [])
        for i in ("defect_failure", "normal_failure", "wrong_class", "partial_bad_item")
    }
    generations = {
        "defect_failure": response("defect_failure", raw="{"),
        "normal_failure": response("normal_failure", raw="no object"),
        "wrong_class": response("wrong_class", [("301", [0, 0, 10, 10])]),
        "partial_bad_item": response(
            "partial_bad_item", [("100", [0, 0, 10, 10]), ("100", [0, 0, 0, 0])]
        ),
    }
    chosen = selection(list(rows), N=4)
    table = recount(rows, generations, ["100", "301"])
    idx = table["image_ids"].index("wrong_class")
    assert table["main"][idx].tolist() == [[0, 0, 1], [0, 1, 0]]
    idx = table["image_ids"].index("defect_failure")
    assert table["main"][idx].tolist() == [[0, 0, 1], [0, 0, 0]]
    idx = table["image_ids"].index("normal_failure")
    assert not table["main"][idx].any()
    assert table["failure_penalty_sensitivity"][idx].tolist() == [[0, 1, 0], [0, 1, 0]]
    assert int(table["failed"].sum()) == 2
    idx = table["image_ids"].index("partial_bad_item")
    assert table["main"][idx, 0].tolist() == [1, 0, 0]
    score = validation_scores(
        list(rows.values()), list(generations.values()), chosen, ["100", "301"]
    )
    assert assert_saved_counts(table, score, chosen, rows)["passed"]
    report = summarize_models({0: table}, rows, chosen, n_resamples=50)
    unsupported = report["models"][0]["main"]["C1"]["301"]
    assert unsupported["recall"]["point"] is None
    assert (
        unsupported["f1"]["point"]
        == score["primary_detection_metrics"]["population_weighted"]["301"]["f1"]
        == 0
    )
    assert unsupported["f1"]["status"] == "interval_withheld"
    assert unsupported["f1"]["conditional_percentile_interval"] is None
    assert unsupported["no_gold_support"]
    broken = deepcopy(score)
    broken["primary_detection_metrics"]["population_weighted"]["100"]["tp"] += 1
    with pytest.raises(ValueError, match="matching differs"):
        assert_saved_counts(table, broken, chosen, rows)
    broken = deepcopy(score)
    broken["primary_detection_metrics"]["population_weighted"]["301"]["f1"] = None
    with pytest.raises(ValueError, match="metric differs"):
        assert_saved_counts(table, broken, chosen, rows)


def test_identical_predictions_have_exact_zero_paired_difference():
    rows, generations, chosen = models()
    table = recount(rows, generations, ["100", "301"])
    report = summarize_models({0: table, 1: deepcopy(table)}, rows, chosen, n_resamples=100)
    result = report["paired_contrasts"][0]["variants"]["main"]["all"]["100"]
    for metric in ("recall", "f1"):
        assert result[metric]["point"] == 0
        assert result[metric]["conditional_percentile_interval"] == [0, 0]
        assert result[metric]["status"] == "paired_identical_empirical_zero"
    assert report["models"][0]["main"]["all"]["301"]["f1"]["point"] is None


def test_paired_improvement_and_order_invariance():
    rows, generations, chosen = models()
    later = {i: response(i, [("100", [0, 0, 10, 10])]) for i in rows}
    old = recount(rows, generations, ["100"])
    new = recount(rows, later, ["100"])
    report = summarize_models({0: old, 2: new}, rows, chosen, n_resamples=100)
    reversed_rows = dict(reversed(list(rows.items())))
    reversed_generations = dict(reversed(list(generations.items())))
    table = recount(reversed_rows, reversed_generations, ["100"])
    assert np.array_equal(table["main"], old["main"])
    other = summarize_models(
        {2: new, 0: table}, reversed_rows, list(reversed(chosen)), n_resamples=100
    )
    assert report == other
    delta = report["paired_contrasts"][0]["variants"]["main"]["all"]["100"]["recall"]
    assert delta["point"] == pytest.approx(2 / 3)
    assert delta["conditional_percentile_interval"][0] < delta["conditional_percentile_interval"][1]


def test_rescaled_sampling_mass_census_seed_and_singleton():
    chosen = (
        selection(["a", "b", "c"])
        + selection(["d", "e"], N=2, stratum="C2:100")
        + selection(["f"], N=10, stratum="C3:normal")
    )
    got = paired_weights(chosen, n_resamples=100)
    assert np.allclose(got["draws"][:, :3].sum(axis=1), 6)
    assert (got["draws"][:, 3:5] == 1).all()
    assert (got["draws"][:, 5] == 10).all()
    assert (got["draws"] >= 0).all()
    assert got["unsupported_noncensus_singleton_strata"] == ["C3:normal"]
    assert got["sha256"] == paired_weights(list(reversed(chosen)), n_resamples=100)["sha256"]
    rows = {"f": row("f", client="C3", boxes=[defect()])}
    table = recount(rows, {"f": response("f")}, ["100"])
    report = summarize_models(
        {0: table}, rows, selection(["f"], N=10, stratum="C3:100"), n_resamples=50
    )
    result = report["models"][0]["main"]["all"]["100"]["recall"]
    assert result["point"] == 0 and result["status"] == "interval_withheld"
    assert result["conditional_percentile_interval"] is None


def test_rescaled_linear_variance_identity_not_a_coverage_study():
    # Enumerate the nine equally likely n-1 draws for n=3; no Monte Carlo tolerance.
    counts = np.asarray([np.bincount(draw, minlength=3) for draw in product(range(3), repeat=2)])
    y = np.asarray([0.0, 1.0, 3.0])
    n, N = 3, 6
    totals = rescaled_block(counts, N) @ y
    expected = N**2 * (1 - n / N) * y.var(ddof=1) / n
    assert totals.var() == pytest.approx(expected, abs=1e-12)
    assert totals.mean() == pytest.approx(N * y.mean())


def test_group_audit_rejects_cluster_interpretation_and_bad_strata():
    population = [
        row("a", boxes=[defect()]),
        row("b", boxes=[]),
        row("c", boxes=[defect()], group="g2"),
    ]
    chosen = selection(["a"], N=2) + selection(["b"], N=1, stratum="C1:normal")
    audit = audit_contract(chosen, population)
    assert not audit["group_interval_supported_by_sampling_contract"]
    assert audit["groups"]["provenance_group"]["groups_crossing_selected_strata"] == 1
    assert audit["strata"][1]["census"]
    broken = deepcopy(chosen)
    broken[0]["stratum"] = "C2:100"
    with pytest.raises(ValueError, match="stratum differs"):
        audit_contract(broken, population)


def test_fixed_hash_selection_membership_is_independently_reproduced():
    import hashlib

    population = [row(i, boxes=[defect()]) for i in ("a", "b", "c")]
    ranked = sorted(
        ("a", "b", "c"),
        key=lambda i: hashlib.sha256(("followup-clean-val:" + i).encode()).hexdigest(),
    )
    chosen = selection(ranked[:2], N=3)
    assert verify_hash_selection(chosen, population, per_stratum=2)["passed"]
    with pytest.raises(ValueError, match="hash ranking"):
        verify_hash_selection(selection(ranked[1:], N=3), population, per_stratum=2)


def test_identity_support_and_resample_limits_are_checked():
    rows, generations, chosen = models()
    with pytest.raises(ValueError, match="identities differ"):
        recount(rows, {k: v for k, v in generations.items() if k != "a"}, ["100"])
    old = recount(rows, generations, ["100"])
    bad = deepcopy(old)
    bad["main"][0, 0, 2] += 1
    with pytest.raises(ValueError, match="gold support"):
        summarize_models({0: old, 1: bad}, rows, chosen, n_resamples=10)
    with pytest.raises(ValueError, match="2000"):
        paired_weights(chosen, n_resamples=2001)


def test_denominators_and_degenerate_or_undefined_draws_are_explicit():
    assert np.isnan(metric_draws(np.array([0, 3, 0]), "recall"))
    assert metric_draws(np.array([0, 3, 0]), "f1") == 0
    assert np.isnan(metric_draws(np.array([0, 0, 0]), "f1"))
    degenerate = interval_summary(np.zeros(20), 0)
    assert degenerate["conditional_percentile_interval"] == [0, 0]
    assert "unseen errors" in degenerate["warning"]
    undefined = interval_summary(np.array([0, np.nan]), 0)
    assert undefined["undefined_resamples"] == 1 and undefined["status"] == "interval_withheld"
    assert undefined["conditional_percentile_interval"] is None
