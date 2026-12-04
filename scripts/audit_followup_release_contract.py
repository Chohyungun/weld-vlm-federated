"""CPU-only metadata/SFT audit; write only a separate report, never the active release."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from followup_quality.contracts import (
    audit_contract,
    file_digest,
    prompt_boundary_probe,
    read_jsonl,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = args.out.resolve()
    if not output.is_relative_to(ROOT / "_workspace/quality"):
        raise ValueError("Audit reports must stay in their separate quality workspace")
    start = time.perf_counter()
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
            raise ValueError(f"Frozen release metadata changed: {name}")
    main_rows = read_jsonl(folder / "pairs.jsonl")
    test_rows = read_jsonl(folder / "test_pairs.jsonl")
    if any(row["split"] not in ("train", "val") for row in main_rows) or any(
        row["split"] != "eval" for row in test_rows
    ):
        raise ValueError("Split membership crossed the main/test files")
    rows = main_rows + test_rows
    rules_path = ROOT / "corpus/rules/limits_v2_pilot.csv"
    with rules_path.open(encoding="utf-8-sig", newline="") as stream:
        rules = list(csv.DictReader(stream))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    receipts = read_jsonl(folder / "source_receipts.jsonl")
    encode_path = ROOT / "data/interim/manifest_v1/encode_progress.jsonl"
    encodes = read_jsonl(encode_path)
    result = audit_contract(
        rows,
        receipts,
        ready,
        rules,
        read_jsonl(folder / "quarantine.jsonl"),
        read_jsonl(folder / "verified_near_edges.jsonl"),
        protocol,
        json.loads((folder / "target_lengths.json").read_text(encoding="utf-8")),
        encodes,
    )
    receipt_lookup = {
        record["image_id"]: (index + 1, record) for index, record in enumerate(receipts)
    }
    encode_lookup = {
        record["image_id"]: (index + 1, record) for index, record in enumerate(encodes)
    }
    for alias in result["source_filename_id_aliases"]:
        line, source_record = receipt_lookup[alias["image_id"]]
        encode_line, encode_record = encode_lookup[alias["image_id"]]
        alias.update(
            source_receipt_evidence={
                "path": str(folder / "source_receipts.jsonl"),
                "line": line,
                "record": source_record,
            },
            prior_encode_evidence={
                "path": str(encode_path.relative_to(ROOT)),
                "line": encode_line,
                "record": encode_record,
            },
            interpretation="Source info.id and image_data.file_name are separate keys. "
            "The saved ID/crop/path/input SHA links agree; no relabeling was performed. "
            "Original label filename linkage was not reopened during this audit.",
        )
    probe = prompt_boundary_probe(ROOT / "vlm/followup_supervision.py", rows)
    result.update(
        schema="followup-release-contract-audit/v1",
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset=str(folder),
        protocol_sha=protocol["sha256"],
        metadata_sha256=metadata_hashes,
        rules_csv_sha256=file_digest(rules_path),
        prompt_boundary=probe,
        execution={
            "cpu_threads": 1,
            "gpu_used": False,
            "images_opened": 0,
            "original_archives_opened": 0,
            "dataset_modified": False,
        },
        implementation_sha256={
            "contracts.py": file_digest(ROOT / "followup_quality/contracts.py"),
            "audit_script.py": file_digest(__file__),
        },
        elapsed_seconds=time.perf_counter() - start,
    )
    result["passed"] = result["passed"] and probe["passed"]
    result["protocol_release_digest_binding"] = (
        protocol["pairs_sha256"] == metadata_hashes["pairs.jsonl"]
        and protocol["final_evaluation"]["sha256"] == metadata_hashes["test_pairs.jsonl"]
        and (ROOT / protocol["final_evaluation"]["path"]).resolve()
        == (folder / "test_pairs.jsonl").resolve()
    )
    if not result["protocol_release_digest_binding"]:
        result["passed"] = False
        result["violation_counts"]["protocol_release_digest_binding"] = 1
    if probe["source_sha256"] != protocol["source_hashes"]["vlm/followup_supervision.py"]:
        result["passed"] = False
        result["prompt_source_changed_after_protocol"] = True
    if any((ROOT / ".git" / name).exists() for name in ("CTO_GATE_OPEN", "MERGE_HEAD")):
        raise RuntimeError("Repository write gate or merge active")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any((ROOT / ".git" / name).exists() for name in ("CTO_GATE_OPEN", "MERGE_HEAD")):
        raise RuntimeError("Repository write gate or merge active")
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "passed",
                    "checked_rows",
                    "checked_boxes",
                    "violation_counts",
                    "elapsed_seconds",
                )
            }
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
