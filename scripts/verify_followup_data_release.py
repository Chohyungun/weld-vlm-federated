"""Independently check the rebuilt release and prior failure cases without showing images."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fl.followup import file_sha, save_json
from data.rawmeta import read_label_zips
from data.convert.geometry import polygon_metrics
from data.label_map import load_label_map
from scripts.build_manifest_v0 import _raw_label
from corpus.rules.limits_loader import load_limits
from corpus.validate.pair_criteria_gate import PairRules, check_text
from data.followup_dataset import location_summary


def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def verify(folder, *, masked_cases, conflict_cases):
    report = json.loads((folder / "READY.json").read_text(encoding="utf-8"))
    for name, key in [
        ("pairs.jsonl", "pairs_sha256"),
        ("test_pairs.jsonl", "test_pairs_sha256"),
        ("source_receipts.jsonl", "source_receipts_sha256"),
    ]:
        if not (file_sha(folder / name) == report[key]):
            raise ValueError(name)
    rows = read_rows(folder / "pairs.jsonl") + read_rows(folder / "test_pairs.jsonl")
    byid = {r["image_id"]: r for r in rows}
    if not (len(byid) == len(rows) == report["retained_rows"]):
        raise ValueError(
            "Dataset release check failed: len(byid) == len(rows) == report['retained_rows']"
        )
    receipts = {r["image_id"]: r for r in read_rows(folder / "source_receipts.jsonl")}
    excluded = {r["image_id"]: r for r in read_rows(folder / "quarantine.jsonl")}
    if not (not set(byid) & set(excluded)):
        raise ValueError("Dataset release check failed: not set(byid) & set(excluded)")
    if not (len(byid) + len(excluded) == report["source_rows"]):
        raise ValueError(
            "Dataset release check failed: len(byid) + len(excluded) == report['source_rows']"
        )
    if not (all((r["split"] in ("train", "val") for r in read_rows(folder / "pairs.jsonl")))):
        raise ValueError(
            "Dataset release check failed: all((r['split'] in ('train', 'val') for r in read_rows(folder / 'pairs.jsonl')))"
        )
    if not (all((r["split"] == "eval" for r in read_rows(folder / "test_pairs.jsonl")))):
        raise ValueError(
            "Dataset release check failed: all((r['split'] == 'eval' for r in read_rows(folder / 'test_pairs.jsonl')))"
        )
    components = defaultdict(set)
    groups = defaultdict(set)
    original_members = defaultdict(set)
    hashes = {}
    class_client = defaultdict(Counter)
    geometry = 0
    for row in rows:
        iid = row["image_id"]
        receipt = receipts[iid]
        if not (
            row["image_path"] == receipt["input_path"] and "histmatch" not in row["image_path"]
        ):
            raise ValueError(
                "Dataset release check failed: row['image_path'] == receipt['input_path'] and 'histmatch' not in row['image_path']"
            )
        sha = receipt["input_sha256"]
        if not (sha not in hashes):
            raise ValueError((iid, hashes.get(sha)))
        hashes[sha] = iid
        components[row["component_id"]].add(row["split"])
        groups[row["provenance_group"]].add(row["split"])
        original_members[receipt["original_member_sha256"]].add(row["split"])
        codes = set()
        for d in row["skeleton"]["defects"]:
            x1, y1, x2, y2 = d["bbox_px"]
            geometry += 1
            codes.add(str(d["type"]))
            if not (0 <= x1 < x2 <= row["width_px"] and 0 <= y1 < y2 <= row["height_px"]):
                raise ValueError(iid)
            if not (receipt["crop"][:2] == [0, 0]):
                raise ValueError(("Untranslated cropped annotation", iid))
            if not (d["size_mm"] is None):
                raise ValueError("Dataset release check failed: d['size_mm'] is None")
        class_client[row["split"] + ":" + row["client"]].update(codes or ["normal"])
        if not (row["expert_reviewed"] is False and row["skeleton"]["verdict"] is None):
            raise ValueError(
                "Dataset release check failed: row['expert_reviewed'] is False and row['skeleton']['verdict'] is None"
            )
        if not (row["input_metadata"]["material"] == row["material"]):
            raise ValueError(
                "Dataset release check failed: row['input_metadata']['material'] == row['material']"
            )
        if not (np.isfinite(row["loss_weight"]) and row["loss_weight"] > 0):
            raise ValueError(
                "Dataset release check failed: np.isfinite(row['loss_weight']) and row['loss_weight'] > 0"
            )
        if row["split"] != "train":
            if not (row["loss_weight"] == 1):
                raise ValueError("Dataset release check failed: row['loss_weight'] == 1")
    if not (all((len(v) == 1 for v in components.values()))):
        raise ValueError(
            "Dataset release check failed: all((len(v) == 1 for v in components.values()))"
        )
    if not (all((len(v) == 1 for v in groups.values()))):
        raise ValueError(
            "Dataset release check failed: all((len(v) == 1 for v in groups.values()))"
        )
    if not (all((len(v) == 1 for v in original_members.values()))):
        raise ValueError(
            "Dataset release check failed: all((len(v) == 1 for v in original_members.values()))"
        )
    for edge in read_rows(folder / "verified_near_edges.jsonl"):
        if edge["a_id"] in byid and edge["b_id"] in byid:
            if not (byid[edge["a_id"]]["split"] == byid[edge["b_id"]]["split"]):
                raise ValueError(
                    "Dataset release check failed: byid[edge['a_id']]['split'] == byid[edge['b_id']]['split']"
                )
    train = [r for r in rows if r["split"] == "train"]
    if not (abs(sum((r["loss_weight"] for r in train)) / len(train) - 1) < 1e-08):
        raise ValueError(
            "Dataset release check failed: abs(sum((r['loss_weight'] for r in train)) / len(train) - 1) < 1e-08"
        )
    # Re-read original label archives; independently compare source class and box multisets.
    original = read_label_zips(ROOT / "data/interim/aihub_labels")
    if not (not original["parse_failures"]):
        raise ValueError("Dataset release check failed: not original['parse_failures']")
    raw = {r.image_id: r for r in original["records"]}
    labelmap = load_label_map(ROOT / "configs/label_map.yaml")
    source_checks = 0
    repair_flags = Counter()
    table = load_limits(str(ROOT / "corpus/rules/limits_v2_pilot.csv"), pilot=True)
    rules = PairRules(
        table.rows, {v.iso_code: v.name_ko for v in labelmap.defect_types.values()}, edition="v2"
    )
    target_cache = set()
    for row in rows:
        rec = raw[row["image_id"]]
        expected = []
        for (xs, ys), case in [] if rec.is_normal else zip(rec.polys, rec.poly_cases):
            name = _raw_label(case)
            if name is None:
                continue
            kind = labelmap.to_defect_type("aihub71761", name)
            if not (kind is not None):
                raise ValueError("Dataset release check failed: kind is not None")
            geom = polygon_metrics(list(zip(xs, ys)), rec.width, rec.height)
            if not (geom.valid and geom.bbox_px is not None):
                raise ValueError(
                    "Dataset release check failed: geom.valid and geom.bbox_px is not None"
                )
            repair_flags.update(geom.flags)
            if not ("multipart_largest_kept" not in geom.flags):
                raise ValueError(("Ambiguous polygon retained", row["image_id"]))
            expected.append((labelmap.iso_code(kind), *geom.bbox_px))
        actual = [(str(d["type"]), *d["bbox_px"]) for d in row["skeleton"]["defects"]]
        if not (sorted(expected) == sorted(actual)):
            raise ValueError(row["image_id"])
        source_checks += 1
        prefix = location_summary(row) + " "
        if not (row["target_text"].startswith(prefix)):
            raise ValueError(row["image_id"])
        original_target = row["target_text"][len(prefix) :]
        cache_key = (
            row["material"],
            tuple(sorted(Counter(str(d["type"]) for d in row["skeleton"]["defects"]).items())),
            original_target,
        )
        if cache_key not in target_cache and row["skeleton"]["defects"]:
            errors, _ = check_text({**row, "target_text": original_target}, rules)
            if not (not errors):
                raise ValueError((row["image_id"], errors))
            target_cache.add(cache_key)
    # Numeric pixel diagnostics only: previously erased box interiors must regain variation.
    mask_source = json.loads((masked_cases).read_text(encoding="utf-8"))
    restored = []
    for old in mask_source["checks"]:
        iid = old["image_id"]
        rec = receipts[iid]
        x1, y1, x2, y2 = old["bbox"]
        with Image.open(ROOT / rec["input_path"]) as im:
            arr = np.asarray(im.convert("L"))
        patch = arr[y1 + 4 : y2 - 4, x1 + 4 : x2 - 4]
        if not patch.size:
            patch = arr[y1:y2, x1:x2]
        restored.append(
            {
                "image_id": iid,
                "old_std": old["std"],
                "new_std": float(patch.std()),
                "retained": iid in byid,
                "excluded_reason": excluded.get(iid, {}).get("reason"),
            }
        )
        if not (patch.std() > 0):
            raise ValueError(iid)
    conflicts = []
    prior = json.loads((conflict_cases).read_text(encoding="utf-8"))
    for old in prior:
        ids = old["ids"]
        rr = [receipts[i] for i in ids]
        same = rr[0]["input_sha256"] == rr[1]["input_sha256"]
        if same:
            if not (all((i in excluded for i in ids))):
                raise ValueError("Dataset release check failed: all((i in excluded for i in ids))")
        conflicts.append(
            {
                "ids": ids,
                "same_unmasked_input": same,
                "same_original_member_bytes": rr[0]["original_member_sha256"]
                == rr[1]["original_member_sha256"],
                "retained": [i in byid for i in ids],
                "quarantine": [excluded.get(i) for i in ids],
            }
        )
    result = {
        "passed": True,
        "pairs_sha256": report["pairs_sha256"],
        "test_pairs_sha256": report["test_pairs_sha256"],
        "checked_rows": len(rows),
        "original_label_rows_rechecked": source_checks,
        "checked_boxes": geometry,
        "rule_text_distinct_contracts_checked": len(target_cache),
        "original_geometry_repair_flags": dict(repair_flags),
        "retained_exact_duplicates": 0,
        "cross_split_components": 0,
        "cross_split_provenance_groups": 0,
        "class_client_images": dict(class_client),
        "restored_masked_examples": restored,
        "prior_label_conflict_pairs": conflicts,
        "limits": [
            "Source reread uses the existing geometry conversion; this is not a separate expert annotation.",
            "Pixel variation is not proof of diagnostic visibility or correct class.",
            "Only known aligned near candidates were screened; previously exposed repartition is developmental.",
        ],
        "script_sha256": file_sha(__file__),
    }
    save_json(folder / "RELEASE_CHECK.json", result, repo=ROOT)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--masked-cases", required=True, type=Path)
    p.add_argument("--conflict-cases", required=True, type=Path)
    args = p.parse_args()
    verify(args.dataset, masked_cases=args.masked_cases, conflict_cases=args.conflict_cases)
