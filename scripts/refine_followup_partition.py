"""Full-resolution near check, ambiguous geometry quarantine and grouped stratification."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fl.followup import guard, save_json, file_sha
from data.followup_dataset import Components, class_image_weights
from data.followup_partition import stratify_components
from data.rawmeta import read_label_zips
from data.convert.geometry import polygon_metrics
from scripts.prepare_followup_data import write_jsonl


def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def refine(source, out):
    guard(ROOT)
    if (out / "READY.json").exists():
        raise ValueError("Completed release is immutable")
    old = json.loads((source / "READY.json").read_text(encoding="utf-8"))
    assert file_sha(source / "pairs.jsonl") == old["pairs_sha256"]
    rows = read_rows(source / "pairs.jsonl") + read_rows(source / "test_pairs.jsonl")
    byid = {r["image_id"]: r for r in rows}
    receipts = read_rows(source / "source_receipts.jsonl")
    receipt_byid = {r["image_id"]: r for r in receipts}
    excluded = read_rows(source / "quarantine.jsonl")
    ambiguous = {}
    raw = read_label_zips(ROOT / "data/interim/aihub_labels")
    assert not raw["parse_failures"]
    for r in raw["records"]:
        if r.image_id not in byid or r.is_normal:
            continue
        flags = set()
        for xs, ys in r.polys:
            g = polygon_metrics(list(zip(xs, ys)), r.width, r.height)
            if "multipart_largest_kept" in g.flags:
                flags.update(g.flags)
        if flags:
            ambiguous[r.image_id] = sorted(flags)
    del raw
    for iid, flags in ambiguous.items():
        excluded.append(
            {
                "image_id": iid,
                "reason": "ambiguous_multipart_original_polygon_quarantine",
                "geometry_flags": flags,
                "alias_of": None,
            }
        )
    rows = [r for r in rows if r["image_id"] not in ambiguous]
    byid = {r["image_id"]: r for r in rows}
    candidates = [
        e
        for e in read_rows(source / "verified_near_edges.jsonl")
        if e["a_id"] in byid and e["b_id"] in byid
    ]

    @lru_cache(maxsize=384)
    def pixels(iid):
        with Image.open(ROOT / byid[iid]["image_path"]) as im:
            return np.asarray(im.convert("L"))

    def compare(edge):
        a = pixels(edge["a_id"]).astype(np.float32)
        b = pixels(edge["b_id"]).astype(np.float32)
        if a.shape != b.shape:
            return None
        mad = float(np.mean(np.abs(a - b), dtype=np.float64))
        if mad >= 2:
            return None
        a -= a.mean()
        b -= b.mean()
        den = np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64))
        corr = float(np.sum(a * b, dtype=np.float64) / den) if den > 0 else 0.0
        if corr <= 0.99:
            return None
        return {
            "a_id": edge["a_id"],
            "b_id": edge["b_id"],
            "mad": mad,
            "corr": corr,
            "resolution": "full",
        }

    near = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, result in enumerate(pool.map(compare, candidates), 1):
            if result:
                near.append(result)
            if n % 1000 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "full_resolution_near_check",
                            "pairs": n,
                            "total": len(candidates),
                        }
                    ),
                    flush=True,
                )
    pixels.cache_clear()
    comps = Components(byid)
    groups = {}
    original_images = {}
    for r in rows:
        iid = r["image_id"]
        comps.union(iid, groups.setdefault(r["provenance_group"], iid))
        original_sha = receipt_byid[iid]["original_member_sha256"]
        comps.union(iid, original_images.setdefault(original_sha, iid))
    for e in near:
        comps.union(e["a_id"], e["b_id"])
    for r in rows:
        r["component_id"] = comps.find(r["image_id"])
    assignment, partition = stratify_components(rows)
    for r in rows:
        r["split"] = assignment[r["image_id"]]
    weights, weight_policy = class_image_weights([r for r in rows if r["split"] == "train"])
    for r in rows:
        r["loss_weight"] = weights.get(r["image_id"], 1.0)
    guard(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pairs.jsonl", [r for r in rows if r["split"] != "eval"])
    write_jsonl(out / "test_pairs.jsonl", [r for r in rows if r["split"] == "eval"])
    write_jsonl(out / "quarantine.jsonl", sorted(excluded, key=lambda r: r["image_id"]))
    write_jsonl(out / "verified_near_edges.jsonl", near)
    guard(ROOT)
    shutil.copyfile(source / "source_receipts.jsonl", out / "source_receipts.jsonl")
    distribution = {}
    for split in ("train", "val", "eval"):
        part = [r for r in rows if r["split"] == split]
        distribution[split] = {
            "images": len(part),
            "components": len({r["component_id"] for r in part}),
            "clients": dict(Counter(r["client"] for r in part)),
            "class_images": dict(
                Counter(c for r in part for c in set(d["type"] for d in r["skeleton"]["defects"]))
            ),
            "normal": sum(not r["skeleton"]["defects"] for r in part),
            "prior_split_membership": dict(Counter(r["original_split"] for r in part)),
        }
    report = {
        **old,
        "parent_release": str(source),
        "parent_release_sha256": file_sha(source / "READY.json"),
        "retained_rows": len(rows),
        "quarantine_counts": dict(Counter(r["reason"] for r in excluded)),
        "weights": weight_policy,
        "distribution": distribution,
        "partition_details": partition,
        "near_candidates_checked_full_resolution": len(candidates),
        "near_edges_joined": len(near),
        "split_policy": "original groups, same original member hash and full-resolution near components; multi-label/client stratification",
        "limits": [
            s.replace(
                "Strict near screening uses 128x72 thumbnails on available candidates;",
                "Full-resolution checks follow thumbnail screening of available candidates;",
            )
            for s in old["limits"]
        ],
        "pairs_sha256": file_sha(out / "pairs.jsonl"),
        "test_pairs_sha256": file_sha(out / "test_pairs.jsonl"),
        "source_receipts_sha256": file_sha(out / "source_receipts.jsonl"),
        "script_sha256": file_sha(__file__),
        "partition_script_sha256": file_sha(ROOT / "data/followup_partition.py"),
    }
    save_json(out / "READY.json", report, repo=ROOT)
    print(
        json.dumps(
            {
                "out": str(out),
                "distribution": distribution,
                "quarantine": report["quarantine_counts"],
                "near_edges": len(near),
                "largest_component": partition["largest_component"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    refine(a.source, a.out)
