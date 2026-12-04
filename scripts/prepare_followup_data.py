"""Rebuild post-publication data from original label/image ZIPs, without expert claims.

No pixels leave this local process. Reuses the unmasked uniform JPEG tiles only
after reproducing their bytes from the original ZIP member and recorded crop.
"""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
import csv
import hashlib
from pathlib import Path
import sys
import zipfile
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fl.followup import guard, save_json, file_sha
from data.followup_dataset import (
    Components,
    exact_duplicate_policy,
    strict_near,
    assign_group_splits,
    class_image_weights,
    location_summary,
)
from data.rawmeta import read_label_zips
from data.label_map import load_label_map
from data.convert.geometry import polygon_metrics
from scripts.build_manifest_v0 import _raw_label, _norm_case, OUT_OF_LABEL_SPACE
from corpus.generate.make_pairs_pilot import assemble_record, clause_basis
from corpus.generate.pairs_text_v2 import augment_basis
from corpus.rules.limits_loader import load_limits


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_jsonl(path, rows):
    guard(ROOT)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    guard(ROOT)
    temp.replace(path)


def prepare(out):
    guard(ROOT)
    if (out / "READY.json").exists():
        raise ValueError("Immutable completed dataset already exists")
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(ROOT / "data/interim/manifest_v1/manifest.csv")
    plans = {
        r["image_id"]: r
        for r in map(
            json.loads,
            (ROOT / "data/interim/manifest_v1/encode_progress.jsonl")
            .read_text(encoding="utf-8")
            .splitlines(),
        )
    }
    source_paths = list((ROOT / "data/interim/aihub_labels").glob("*.zip"))
    source_digests = {
        str(p.relative_to(ROOT)).replace("\\", "/"): file_sha(p) for p in source_paths
    }
    print(json.dumps({"stage": "original_labels", "archives": len(source_paths)}), flush=True)
    raw = read_label_zips(ROOT / "data/interim/aihub_labels")
    if raw["parse_failures"]:
        raise ValueError(raw["parse_failures"])
    raw_by_id = {r.image_id: r for r in raw["records"]}
    if len(raw_by_id) != len(raw["records"]):
        raise ValueError("Duplicate original IDs")
    lm = load_label_map(ROOT / "configs/label_map.yaml")
    names = {v.iso_code: v.name_ko for v in lm.defect_types.values()}
    table = load_limits(str(ROOT / "corpus/rules/limits_v2_pilot.csv"), pilot=True)
    basis = {m: augment_basis(clause_basis(table, m), table, m) for m in ("ST", "AL")}
    frozen_ann = defaultdict(list)
    for a in read_csv(ROOT / "data/interim/manifest_v1/annotations.csv"):
        frozen_ann[a["image_id"]].append(a)
    archive_paths = [
        p for p in (ROOT / "data/raw/aihub71761/_zips").glob("*.zip") if zipfile.is_zipfile(p)
    ]
    archives = {}
    for p in archive_paths:
        print(
            json.dumps(
                {
                    "stage": "cache_original_archive_in_local_ram",
                    "archive": p.name,
                    "bytes": p.stat().st_size,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        archives[p.name] = zipfile.ZipFile(BytesIO(p.read_bytes()))
    members = defaultdict(list)
    for name, z in archives.items():
        for member in z.namelist():
            if member.lower().endswith((".jpg", ".jpeg", ".png")):
                members[Path(member).stem].append((name, member))
    rows = []
    excluded = {}
    receipts = []
    thumbs = []
    input_hashes = {}
    raw_comparison = Counter()

    def process(item):
        index, m = item
        guard(ROOT)
        iid = m["image_id"]
        r = raw_by_id.get(iid)
        plan = plans.get(iid)
        if r is None or plan is None:
            return {"excluded_id": iid, "reason": "missing_original_label_or_tile_plan"}
        anns = []
        invalid = []
        for (xs, ys), case in [] if r.is_normal else zip(r.polys, r.poly_cases):
            if _norm_case(case) in OUT_OF_LABEL_SPACE:
                invalid.append("out_of_label_space")
                continue
            label = _raw_label(case)
            if label is None:
                continue
            kind = lm.to_defect_type("aihub71761", label)
            if kind is None:
                invalid.append("unmapped_label")
                continue
            g = polygon_metrics(list(zip(xs, ys)), r.width, r.height)
            if not g.valid or g.bbox_px is None:
                invalid.append("invalid_original_geometry")
                continue
            b = g.bbox_px
            anns.append(
                {
                    "ann_id": f"{iid}#{len(anns)}",
                    "iso_code": lm.iso_code(kind),
                    "geom_valid": True,
                    "bbox_x1_px": b[0],
                    "bbox_y1_px": b[1],
                    "bbox_x2_px": b[2],
                    "bbox_y2_px": b[3],
                    "major_axis_px": round(g.major_axis_px, 2),
                    "equiv_diameter_px": round(g.equiv_diameter_px, 2),
                }
            )
        if invalid or (not r.is_normal and not anns):
            return {
                "excluded_id": iid,
                "reason": ";".join(sorted(set(invalid or ["defect_without_valid_geometry"]))),
            }
        actual = sorted(
            (
                a["iso_code"],
                *(int(a[k]) for k in ["bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px"]),
            )
            for a in anns
        )
        previous = sorted(
            (
                str(a["iso_code"]),
                *(
                    int(float(a[k]))
                    for k in ["bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px"]
                ),
            )
            for a in frozen_ann[iid]
            if a["geom_valid"].lower() == "true"
        )
        candidates = members.get(Path(r.file_name).stem, [])
        expected = r.zip_name.replace("TL_", "Training__TS_").replace("VL_", "Validation__VS_")
        exact = [x for x in candidates if x[0] == expected]
        if exact:
            candidates = exact
        if len(candidates) != 1:
            return {"excluded_id": iid, "reason": "ambiguous_or_missing_original_image"}
        archive, member = candidates[0]
        blob = archives[archive].read(member)
        with Image.open(BytesIO(blob)) as original:
            if original.size != (r.width, r.height):
                raise ValueError(f"Original size mismatch {iid}")
            tile = original.convert("L").crop(tuple(plan["box"]))
            buffer = BytesIO()
            tile.save(buffer, format="JPEG", quality=74, progressive=False, optimize=False)
        expected_bytes = buffer.getvalue()
        path = ROOT / plan["rel_path"]
        current = path.read_bytes()
        if current != expected_bytes:
            raise ValueError(f"Unmasked tile no longer reproduces original: {iid}")
        with Image.open(BytesIO(current)) as image:
            thumb = np.array(image.resize((128, 72), Image.Resampling.BILINEAR), dtype=np.uint8)
        client = m["client"] or (
            "C3"
            if r.material == "AL"
            else "C1"
            if int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16) % 100 < 62
            else "C2"
        )
        mm = {
            **m,
            "rel_path": plan["rel_path"],
            "client": client,
            "split": "train",
            "has_defect": bool(anns),
        }
        pair, skipped = assemble_record(mm, anns, names, basis[r.material], edition="v2")
        if pair is None or skipped:
            raise ValueError("Unexpected label loss")
        pair["target_text"] = location_summary(pair) + " " + pair["target_text"]
        pair.update(
            original_split=m["split"],
            provenance_group=m["group_id"],
            expert_reviewed=False,
            verification="original_annotation_reproduced_and_automatically_checked",
        )
        pair["input_metadata"] = {
            "material": r.material,
            "thickness_mm": None,
            "px_per_mm": None,
            "quality_level": None,
            "rule_set": "KR-RULES-P2-pilot" if r.material == "ST" else None,
            "expert_reviewed": False,
        }
        sha = hashlib.sha256(current).hexdigest()
        receipt = {
            "image_id": iid,
            "original_image_archive": archive,
            "original_image_member": member,
            "original_member_sha256": hashlib.sha256(blob).hexdigest(),
            "label_archive": r.zip_name,
            "crop": plan["box"],
            "input_path": plan["rel_path"],
            "input_sha256": sha,
            "original_annotation_matches_previous": actual == previous,
        }
        return {
            "row": pair,
            "receipt": receipt,
            "thumb": thumb,
            "sha": sha,
            "same": actual == previous,
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, result in enumerate(pool.map(process, enumerate(manifest))):
            if "excluded_id" in result:
                excluded[result["excluded_id"]] = result["reason"]
            else:
                rows.append(result["row"])
                receipts.append(result["receipt"])
                thumbs.append(result["thumb"])
                input_hashes[result["row"]["image_id"]] = result["sha"]
                raw_comparison["same" if result["same"] else "corrected_from_original"] += 1
            if (index + 1) % 1000 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "raw_image_and_label_reproduction",
                            "images": index + 1,
                            "total": len(manifest),
                        }
                    ),
                    flush=True,
                )
    for z in archives.values():
        z.close()
    write_jsonl(out / "source_receipts.jsonl", receipts)
    exact_excluded, aliases = exact_duplicate_policy(rows, input_hashes)
    excluded.update(exact_excluded)
    comps = Components([r["image_id"] for r in rows])
    original_groups = {}
    for r in rows:
        comps.union(r["image_id"], original_groups.setdefault(r["provenance_group"], r["image_id"]))
    hashes = {}
    for r in rows:
        comps.union(r["image_id"], hashes.setdefault(input_hashes[r["image_id"]], r["image_id"]))
    thumb_by_id = {r["image_id"]: t for r, t in zip(rows, thumbs)}
    near = []
    candidate_count = 0
    for name in ("edges.csv", "undecided.csv"):
        for edge in read_csv(ROOT / "data/interim/neardup_edges_v1" / name):
            a, b = edge["a_id"], edge["b_id"]
            if a not in thumb_by_id or b not in thumb_by_id:
                continue
            candidate_count += 1
            accepted, mad, corr = strict_near(thumb_by_id[a], thumb_by_id[b])
            if accepted:
                comps.union(a, b)
                near.append({"a_id": a, "b_id": b, "mad": mad, "corr": corr})
    rows = [r for r in rows if r["image_id"] not in excluded]
    assigned = assign_group_splits(rows, comps)
    for r in rows:
        r["split"] = assigned[r["image_id"]]
        r["component_id"] = comps.find(r["image_id"])
    weights, weight_policy = class_image_weights([r for r in rows if r["split"] == "train"])
    for r in rows:
        r["loss_weight"] = weights.get(r["image_id"], 1.0)
    split_groups = defaultdict(set)
    for r in rows:
        split_groups[r["split"]].add(r["component_id"])
    assert all(
        not split_groups[a] & split_groups[b]
        for a, b in [("train", "val"), ("train", "eval"), ("val", "eval")]
    )
    write_jsonl(out / "pairs.jsonl", [r for r in rows if r["split"] != "eval"])
    write_jsonl(out / "test_pairs.jsonl", [r for r in rows if r["split"] == "eval"])
    write_jsonl(
        out / "quarantine.jsonl",
        [
            {"image_id": i, "reason": reason, "alias_of": aliases.get(i)}
            for i, reason in sorted(excluded.items())
        ],
    )
    write_jsonl(out / "verified_near_edges.jsonl", near)
    distribution = {}
    for split in ("train", "val", "eval"):
        part = [r for r in rows if r["split"] == split]
        distribution[split] = {
            "images": len(part),
            "components": len(split_groups[split]),
            "clients": dict(Counter(r["client"] for r in part)),
            "class_images": dict(
                Counter(
                    c for r in part for c in set(str(d["type"]) for d in r["skeleton"]["defects"])
                )
            ),
            "normal": sum(not r["skeleton"]["defects"] for r in part),
            "prior_split_membership": dict(Counter(r["original_split"] for r in part)),
        }
    report = {
        "schema": "weld-followup-data/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expert_review": {
            "available": False,
            "required_to_start": False,
            "reason": "User: project funding unavailable; expert review impossible",
            "claim_limit": "Automatic consistency and original-source checks only; not domain validation",
        },
        "source_label_sha256": source_digests,
        "source_rows": len(manifest),
        "retained_rows": len(rows),
        "quarantine_counts": dict(Counter(excluded.values())),
        "original_annotation_comparison": dict(raw_comparison),
        "preprocessing": "original recorded tile, common grayscale/JPEG74; no border mask, no histogram fitting, no new learned preprocessing",
        "weights": weight_policy,
        "distribution": distribution,
        "near_candidates_checked": candidate_count,
        "near_edges_joined": len(near),
        "split_policy": "group disjoint 80/10/10 deterministic repartition using original groups, exact inputs and verified aligned near edges",
        "limits": [
            "Repartition of previously exposed data, not a new unseen external test set; old results remain unchanged.",
            "Strict near screening uses 128x72 thumbnails on available candidates; large-shift/unproposed near duplicates remain unverified.",
            "Source annotations can contain semantic errors undetectable without domain review.",
            "Rule table remains pilot scope; AL rules and measured scale/thickness/quality are unavailable.",
        ],
        "pairs_sha256": file_sha(out / "pairs.jsonl"),
        "test_pairs_sha256": file_sha(out / "test_pairs.jsonl"),
        "source_receipts_sha256": file_sha(out / "source_receipts.jsonl"),
        "script_sha256": file_sha(__file__),
    }
    save_json(out / "READY.json", report, repo=ROOT)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.absolute()
    if not out.is_relative_to(ROOT / "data/processed") or out == ROOT / "data/processed":
        raise ValueError("New data directory required")
    prepare(out)
