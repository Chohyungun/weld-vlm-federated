"""Whole-component multi-label/client stratification; never split linked samples."""

from collections import Counter, defaultdict
import hashlib
import numpy as np


def stratify_components(rows, seed=20261203):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["component_id"]].append(r)
    feature_counts = {}
    totals = Counter()
    for group, items in grouped.items():
        vector = Counter()
        for r in items:
            codes = {str(d["type"]) for d in r["skeleton"]["defects"]} or {"normal"}
            vector["images"] += 1
            vector["client:" + r["client"]] += 1
            for c in codes:
                vector["class:" + c] += 1
                vector["joint:" + r["client"] + ":" + c] += 1
        feature_counts[group] = vector
        totals.update(vector)
    features = sorted(totals)
    splits = ("train", "val", "eval")
    target = np.array([[totals[k] * p for k in features] for p in (0.8, 0.1, 0.1)], dtype=float)
    scale = np.maximum(target, 1.0)
    importance = np.array(
        [
            4.0 if k.startswith("class:") else 2.0 if k.startswith("joint:") else 1.0
            for k in features
        ]
    )
    counts = np.zeros_like(target)
    assignment = {}
    ordered = sorted(
        grouped,
        key=lambda k: (-len(grouped[k]), hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()),
    )
    for key in ordered:
        vector = np.array([feature_counts[key][k] for k in features], dtype=float)
        # Change in normalized squared deficit, penalizing overfill as well as underfill.
        delta = (
            ((counts + vector - target) ** 2 - (counts - target) ** 2) / scale * importance
        ).sum(axis=1)
        chosen = int(np.argmin(delta))
        counts[chosen] += vector
        assignment[key] = splits[chosen]
    # Whole-group local improvements reduce artifacts of greedy insertion order.
    for _ in range(4):
        moved = 0
        for key in reversed(ordered):
            src = splits.index(assignment[key])
            vector = np.array([feature_counts[key][k] for k in features], dtype=float)
            remove = (
                ((counts[src] - vector - target[src]) ** 2 - (counts[src] - target[src]) ** 2)
                / scale[src]
                * importance
            ).sum()
            add = (
                ((counts + vector - target) ** 2 - (counts - target) ** 2) / scale * importance
            ).sum(axis=1)
            delta = add + remove
            delta[src] = 0
            dst = int(np.argmin(delta))
            if delta[dst] < -1e-9:
                counts[src] -= vector
                counts[dst] += vector
                assignment[key] = splits[dst]
                moved += 1
        if not moved:
            break
    return {r["image_id"]: assignment[r["component_id"]] for r in rows}, {
        "method": "whole-component greedy and local-improvement squared deficits over size, client, class and client-class counts",
        "target_fractions": dict(zip(splits, (0.8, 0.1, 0.1))),
        "achieved_features": {
            s: {k: int(v) for k, v in zip(features, c)} for s, c in zip(splits, counts)
        },
        "largest_component": max(map(len, grouped.values())),
        "note": "Targets can be infeasible with large linked components; achieved support is reported, never manufactured.",
    }
