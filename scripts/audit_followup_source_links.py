"""Recheck aliases in original label ZIPs; no image archive or image pixels opened."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.convert.tiling import plan_tile
from followup_quality.contracts import file_digest, read_jsonl
from followup_quality.source_links import (
    code_evidence,
    recompute_plan,
    scan_label_archives,
    selected_ids,
    verify_link,
)


def guard():
    if any((ROOT / ".git" / name).exists() for name in ("CTO_GATE_OPEN", "MERGE_HEAD")):
        raise RuntimeError("Repository write gate or merge active")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/processed/followup_clean_v2_20261203")
    )
    parser.add_argument(
        "--image-id",
        action="append",
        help="Explicit IDs; default: all receipt aliases and representative contracts",
    )
    parser.add_argument("--controls-per-contract", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = args.out.resolve()
    allowed = ROOT / "_workspace/source_links"
    if not output.is_relative_to(allowed):
        raise ValueError("Report must remain inside the separate source-links workspace")
    if args.controls_per_contract < 0:
        raise ValueError("Negative control count")
    started = time.perf_counter()
    folder = args.dataset
    ready = json.loads((folder / "READY.json").read_text(encoding="utf-8"))
    metadata_hashes = {}
    for name, key in [
        ("pairs.jsonl", "pairs_sha256"),
        ("test_pairs.jsonl", "test_pairs_sha256"),
        ("source_receipts.jsonl", "source_receipts_sha256"),
    ]:
        metadata_hashes[name] = file_digest(folder / name)
        if metadata_hashes[name] != ready[key]:
            raise ValueError(f"Release metadata differs from its receipt: {name}")
    receipts = read_jsonl(folder / "source_receipts.jsonl")
    rows = read_jsonl(folder / "pairs.jsonl") + read_jsonl(folder / "test_pairs.jsonl")
    quarantine = read_jsonl(folder / "quarantine.jsonl")
    encodes_path = ROOT / "data/interim/manifest_v1/encode_progress.jsonl"
    encodes = read_jsonl(encodes_path)
    by_id = {row["image_id"]: row for row in rows}
    recs = {row["image_id"]: row for row in receipts}
    encoded = {row["image_id"]: row for row in encodes}
    excluded = {row["image_id"]: row for row in quarantine}
    if len(recs) != len(receipts) or len(encoded) != len(encodes):
        raise ValueError("Duplicate metadata IDs must not be silently overwritten")
    chosen, aliases, contracts = selected_ids(
        receipts, rows, controls_per_contract=args.controls_per_contract
    )
    if args.image_id:
        chosen = sorted(set(args.image_id))
    if any(image_id not in recs for image_id in chosen):
        raise ValueError("Requested ID lacks a source receipt")
    archive_names = sorted({recs[image_id]["label_archive"] for image_id in chosen})
    label_root = ROOT / "data/interim/aihub_labels"
    expected = {Path(path).name: digest for path, digest in ready["source_label_sha256"].items()}
    if any(name not in expected for name in archive_names):
        raise ValueError("A source label archive is not registered")
    records, scan_stats, scan_errors = scan_label_archives(
        [label_root / name for name in archive_names], chosen, expected_hashes=expected
    )
    tile = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))["preprocess"][
        "tile"
    ]
    if tile["k"] != 1 or tile["padding"] != "forbidden" or tile["tau_mode"] != "band_containment":
        raise ValueError("Production tile specification changed")
    spec = {
        "tile_w": int(tile["tile_size"][0]),
        "tile_h": int(tile["tile_size"][1]),
        "stride_x": int(tile["stride_x"]),
        "align": 8 if tile["align8"] else 1,
        "seed": int(tile["selection_seed"]),
    }
    results = []
    rec_line = {row["image_id"]: line for line, row in enumerate(receipts, 1)}
    enc_line = {row["image_id"]: line for line, row in enumerate(encodes, 1)}
    for image_id in chosen:
        matches = records.get(image_id, [])
        plan = recompute_plan(matches[0], spec, plan_tile) if len(matches) == 1 else None
        result = verify_link(
            image_id,
            matches,
            recs.get(image_id),
            encoded.get(image_id),
            row=by_id.get(image_id),
            quarantine=excluded.get(image_id),
            plan=plan,
        )
        result["evidence_locations"] = {
            "source_receipt": {
                "path": str(folder / "source_receipts.jsonl"),
                "line": rec_line.get(image_id),
            },
            "encode_receipt": {
                "path": str(encodes_path.relative_to(ROOT)),
                "line": enc_line.get(image_id),
            },
        }
        results.append(result)
    evidence = code_evidence(ROOT)
    result = {
        "schema": "followup-source-link-audit/v1",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not scan_errors and all(row["passed"] for row in results),
        "selection": {
            "method": "explicit_ids"
            if args.image_id
            else "all_receipt_aliases_and_sha256_selected_controls",
            "selected_count": len(chosen),
            "receipt_alias_count": len(aliases),
            "available_material_label_contracts": contracts,
            "controls_per_contract": args.controls_per_contract,
            "selected_ids": chosen,
        },
        "source_archives": scan_stats,
        "source_scan_errors": scan_errors,
        "classification_counts": dict(Counter(row["classification"] for row in results)),
        "release_membership_counts": dict(
            Counter(row.get("release_membership", "unresolved") for row in results)
        ),
        "results": results,
        "production_tile_spec": spec,
        "production_code_evidence": evidence,
        "metadata_sha256": metadata_hashes,
        "encoding_receipt_sha256": file_digest(encodes_path),
        "execution": {
            "cpu_threads": 1,
            "gpu_used": False,
            "image_archives_opened": 0,
            "image_files_opened": 0,
            "label_json_read": sum(row["json_members_read"] for row in scan_stats),
            "dataset_modified": False,
            "training_source_modified": False,
        },
        "limits": [
            "Original label-to-filename links are directly checked; source image pixels are not reopened.",
            "Input image SHA values are compared between saved receipts, not recomputed from images here.",
            "Reusing the production pixel-free tile planner validates saved planning, not an independent image reproduction.",
            "Source label consistency does not establish semantic or expert correctness.",
            "Controls are representative metadata checks, not exhaustive annotation or image-quality validation.",
        ],
        "research_progress": {
            "F28": "Original filename alias and selected source linkages rechecked without relabeling.",
            "F29": "Selected source label -> receipt -> retained SFT class-count linkage verified; no new expert targets.",
            "all_F28_F29_requirements_complete": False,
        },
        "implementation_sha256": {
            "module": file_digest(ROOT / "followup_quality/source_links.py"),
            "runner": file_digest(__file__),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    guard()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    guard()
    os.replace(temp, output)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "passed",
                    "classification_counts",
                    "release_membership_counts",
                    "elapsed_seconds",
                )
            }
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
