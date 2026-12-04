"""Data policies for the post-publication study; frozen study files stay untouched."""

from collections import Counter, defaultdict
import hashlib
import math
import numpy as np


class Components:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        if a not in self.parent or b not in self.parent:
            return
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def label_signature(row):
    return (
        row["material"],
        tuple(sorted((str(d["type"]), *d["bbox_px"]) for d in row["skeleton"]["defects"])),
    )


def location_summary(row):
    """Describe only labelled box centres; never invent morphology or causes."""
    names = {"100": "균열", "2011": "기공", "301": "슬래그", "401": "융합불량"}
    positions = Counter()
    for d in row["skeleton"]["defects"]:
        x1, y1, x2, y2 = d["bbox_px"]
        ix = min(2, max(0, int(3 * (x1 + x2) / 2 / row["width_px"])))
        iy = min(2, max(0, int(3 * (y1 + y2) / 2 / row["height_px"])))
        positions[(str(d["type"]), iy, ix)] += 1
    if not positions:
        return "주석상 결함 상자가 없다. 결함이 없거나 안전하다는 보증은 아니다."
    parts = [
        f"{('상단', '중단', '하단')[y]} {('왼쪽', '가운데', '오른쪽')[x]}에 {names[c]} {n}개"
        for (c, y, x), n in sorted(positions.items())
    ]
    return "상자 중심을 기준으로 " + ", ".join(parts) + "가 표시된다."


def exact_duplicate_policy(rows, hashes):
    groups = defaultdict(list)
    for row in rows:
        groups[hashes[row["image_id"]]].append(row)
    excluded, aliases = {}, {}
    for group in groups.values():
        if len(group) < 2:
            continue
        if len({label_signature(r) for r in group}) > 1:
            for r in group:
                excluded[r["image_id"]] = "identical_input_conflicting_annotation_quarantine"
        else:
            keep = min(r["image_id"] for r in group)
            for r in group:
                if r["image_id"] != keep:
                    excluded[r["image_id"]] = "identical_input_same_annotation_deduplicated"
                    aliases[r["image_id"]] = keep
    return excluded, aliases


def near_metrics(a, b):
    a, b = np.asarray(a, dtype=np.float32).ravel(), np.asarray(b, dtype=np.float32).ravel()
    mad = float(np.abs(a - b).mean())
    aa, bb = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    corr = float(np.dot(aa, bb) / denom) if denom > 0 else 0.0
    return mad, corr


def strict_near(a, b):
    mad, corr = near_metrics(a, b)
    return mad < 2.0 and corr > 0.99, mad, corr


def assign_group_splits(rows, components, seed=20261203):
    """Repartition whole provenance/verified-similarity components, preserving clients.

    This is a new development partition of previously exposed data, never a claim
    of a previously unseen external test set. No score or model output is used.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[components.find(r["image_id"])].append(r)
    counts = Counter()
    target = {"train": 0.8 * len(rows), "val": 0.1 * len(rows), "eval": 0.1 * len(rows)}
    assignments = {}
    for key, group in sorted(
        groups.items(),
        key=lambda kv: (-len(kv[1]), hashlib.sha256(f"{seed}:{kv[0]}".encode()).hexdigest()),
    ):
        # Relative remaining capacity keeps large components in training.
        split = max(target, key=lambda s: (target[s] - counts[s]) / target[s])
        if len(group) > target[split] and len(group) <= target["train"]:
            split = "train"
        counts[split] += len(group)
        for r in group:
            assignments[r["image_id"]] = split
    return assignments


def class_image_weights(rows, cap=4.0):
    """Bounded inverse-square-root image frequency, using train labels only.

    Multi-label images use the largest class weight; normal images remain.
    Every image is visited once each epoch: these are loss weights, not resampling.
    """
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Weight fitting requires nonempty training data only")
    counts = Counter(c for r in rows for c in set(str(d["type"]) for d in r["skeleton"]["defects"]))
    normal = sum(not r["skeleton"]["defects"] for r in rows)
    counts["normal"] = normal
    reference = max(counts.values())
    raw = {k: min(cap, math.sqrt(reference / n)) for k, n in counts.items() if n}
    per_row = {
        r["image_id"]: max(raw[str(d["type"])] for d in r["skeleton"]["defects"])
        if r["skeleton"]["defects"]
        else raw["normal"]
        for r in rows
    }
    average = sum(per_row.values()) / len(per_row)
    return {i: w / average for i, w in per_row.items()}, {
        "counts": dict(counts),
        "raw": raw,
        "normalizer": average,
        "cap": cap,
    }


def validation_stratum(row):
    # Disjoint exact label-set strata permit valid population/sample weighting.
    codes = sorted({str(d["type"]) for d in row["skeleton"]["defects"]})
    return row["client"] + ":" + ("+".join(codes) if codes else "normal")


def select_validation_coverage(rows, per_stratum=16):
    groups = defaultdict(list)
    for r in rows:
        if r["split"] != "val":
            raise ValueError("Validation selection cannot use training or test rows")
        groups[validation_stratum(r)].append(r)
    selected = []
    for key, group in sorted(groups.items()):
        group.sort(
            key=lambda r: hashlib.sha256(
                ("followup-clean-val:" + r["image_id"]).encode()
            ).hexdigest()
        )
        chosen = group[:per_stratum]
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
