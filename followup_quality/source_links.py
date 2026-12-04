"""Read original label JSON and verify image-name aliases without opening images."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import zipfile

from followup_quality.contracts import file_digest


CASE_CODES = {"crack": "100", "porosity": "2011", "slaginclusion": "301", "lackoffusion": "401"}


def stem(value):
    return PurePosixPath(str(value).replace("\\", "/")).stem


def label_record(payload, *, archive, member, blob_sha):
    """The record key is info.id; filenames are a different source field."""
    info, image = payload["info"], payload["image_data"]
    identifier = info["id"]
    if isinstance(identifier, bool) or not str(identifier).isdigit():
        raise ValueError("Invalid source info.id")
    annotations = payload.get("annotations") or []
    if any(annotation.get("class") not in ("normal", "defect") for annotation in annotations):
        raise ValueError("Unknown annotation class")
    polygons, counts, failures = [], Counter(), []
    for annotation in annotations:
        coords = annotation.get("coordinate") or {}
        xs, ys = coords.get("x") or [], coords.get("y") or []
        valid = (
            len(xs) >= 3
            and len(xs) == len(ys)
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in xs + ys)
        )
        if valid:
            polygons.append((xs, ys))
        if annotation["class"] == "defect":
            case = str(annotation.get("case", "")).replace("_", "").replace(" ", "").lower()
            if case not in CASE_CODES:
                failures.append("unmapped_defect_case:" + case)
            elif valid:
                counts[CASE_CODES[case]] += 1
            else:
                failures.append("invalid_defect_polygon")
    return {
        "image_id": f"aihub71761:{int(identifier)}",
        "info_id": int(identifier),
        "modality": str(info["type"]),
        "material": str(info["material"]),
        "file_name": str(image["file_name"]),
        "format": str(image["format"]).lower().lstrip("."),
        "width": int(image["width"]),
        "height": int(image["height"]),
        "is_normal": not any(annotation["class"] == "defect" for annotation in annotations),
        "annotation_classes": [annotation["class"] for annotation in annotations],
        "class_counts": dict(counts),
        "geometry_parse_notes": failures,
        "polygons": polygons,
        "label_archive": archive,
        "label_member": member,
        "label_json_sha256": blob_sha,
    }


def scan_label_archives(
    archives, wanted_ids, *, expected_hashes=None, archive_max_bytes=64 * 1024**2
):
    """Single-threaded JSON reads only. Duplicate IDs stay ambiguous; no first-wins join."""
    wanted = set(wanted_ids)
    records, statistics, errors = defaultdict(list), [], []
    for value in sorted(map(Path, archives)):
        if (
            value.suffix.lower() != ".zip"
            or not value.name.startswith(("TL_", "VL_"))
            or value.stat().st_size > archive_max_bytes
        ):
            raise ValueError("Expected a bounded label ZIP, not an image archive")
        before = file_digest(value)
        expected = (expected_hashes or {}).get(value.name)
        if expected is not None and before != expected:
            errors.append({"archive": value.name, "reason": "source_archive_digest_changed"})
        scanned = matched = non_rt = 0
        with zipfile.ZipFile(value) as source:
            for member in source.infolist():
                if not member.filename.lower().endswith(".json"):
                    continue
                scanned += 1
                if member.file_size > 2 * 1024**2:
                    errors.append(
                        {
                            "archive": value.name,
                            "member": member.filename,
                            "reason": "oversized_label_json",
                        }
                    )
                    continue
                try:
                    raw = source.read(member)
                    payload = json.loads(raw.decode("utf-8-sig"))
                    info = payload["info"]
                    if info["type"] != "RT":
                        non_rt += 1
                        continue
                    image_id = "aihub71761:" + str(int(info["id"]))
                    if image_id not in wanted:
                        continue
                    record = label_record(
                        payload,
                        archive=value.name,
                        member=member.filename,
                        blob_sha=hashlib.sha256(raw).hexdigest(),
                    )
                    records[record["image_id"]].append(record)
                    matched += 1
                except (KeyError, ValueError, TypeError, UnicodeError) as error:
                    errors.append(
                        {
                            "archive": value.name,
                            "member": member.filename,
                            "reason": "unreadable_label_json",
                            "detail": str(error),
                        }
                    )
        after = file_digest(value)
        if after != before:
            errors.append({"archive": value.name, "reason": "source_archive_changed_during_read"})
        statistics.append(
            {
                "path": str(value),
                "bytes": value.stat().st_size,
                "sha256": before,
                "unchanged_after_read": before == after,
                "matches_registered_digest": before == expected if expected is not None else None,
                "json_members_read": scanned,
                "selected_records": matched,
                "non_rt": non_rt,
            }
        )
    return dict(records), statistics, errors


def selected_ids(receipts, rows, *, controls_per_contract=1):
    aliases = {
        record["image_id"]
        for record in receipts
        if not stem(record["original_image_member"]).endswith(
            "_" + record["image_id"].split(":")[-1]
        )
    }
    groups = defaultdict(list)
    for row in rows:
        codes = tuple(sorted({str(box["type"]) for box in row["skeleton"]["defects"]}))
        groups[(row["material"], codes)].append(row["image_id"])
    controls = set()
    for group in groups.values():
        controls.update(
            sorted(
                group,
                key=lambda image_id: hashlib.sha256(
                    ("source-link-control:" + image_id).encode()
                ).hexdigest(),
            )[:controls_per_contract]
        )
    return sorted(aliases | controls), sorted(aliases), len(groups)


def recompute_plan(record, spec, planner):
    """Run the existing pixel-free production planner using original label geometry."""
    band = None
    if record["is_normal"] and record["polygons"]:
        xs, ys = max(record["polygons"], key=lambda pair: max(pair[1]) - min(pair[1]))
        band = (min(xs), min(ys), max(xs), max(ys))
    plan = planner(
        image_id=record["image_id"],
        width=record["width"],
        height=record["height"],
        is_normal=record["is_normal"],
        band=band,
        tile_w=spec["tile_w"],
        tile_h=spec["tile_h"],
        stride_x=spec["stride_x"],
        align=spec["align"],
        seed=spec["seed"],
    )
    return {
        "box": list(plan.box) if plan.box is not None else None,
        "reason": plan.reason,
        "n_candidates": plan.n_candidates,
        "source_band_bbox": list(band) if band is not None else None,
    }


def verify_link(
    image_id, source_matches, receipt, encoding, *, row=None, quarantine=None, plan=None
):
    violations = []

    def check(condition, reason):
        if not condition:
            violations.append(reason)

    check(receipt is not None, "missing_source_receipt")
    check(encoding is not None, "missing_encode_receipt")
    check(len(source_matches) == 1, "missing_or_ambiguous_original_label_id")
    if not receipt or not encoding or len(source_matches) != 1:
        return {
            "image_id": image_id,
            "passed": False,
            "classification": "unresolved_source_link",
            "violations": violations,
            "matching_source_label_records": len(source_matches),
        }
    record = source_matches[0]
    check(
        record["image_id"] == image_id == receipt["image_id"] == encoding["image_id"],
        "record_id_link_mismatch",
    )
    check(record["label_archive"] == receipt["label_archive"], "label_archive_link_mismatch")
    check(
        stem(record["file_name"]) == stem(receipt["original_image_member"]),
        "source_filename_link_mismatch",
    )
    declared_suffix = PurePosixPath(receipt["original_image_member"]).suffix.lower().lstrip(".")
    check(declared_suffix == record["format"], "source_file_format_mismatch")
    expected_archive = (
        record["label_archive"].replace("TL_", "Training__TS_").replace("VL_", "Validation__VS_")
    )
    check(expected_archive == receipt["original_image_archive"], "image_archive_pairing_mismatch")
    check(record["modality"] == "RT", "unexpected_modality")
    check(record["material"] in ("ST", "AL"), "unknown_material")
    expected_path = f"data/interim/tiles_v1/RT/{record['material']}/{record['info_id']}.jpg"
    check(
        receipt["input_path"].replace("\\", "/")
        == encoding["rel_path"].replace("\\", "/")
        == expected_path,
        "output_id_material_path_mismatch",
    )
    check(receipt["input_sha256"] == encoding["sha256"], "encode_input_digest_mismatch")
    check(receipt["crop"] == encoding["box"], "saved_crop_link_mismatch")
    crop = receipt["crop"]
    valid_crop = (
        len(crop) == 4
        and 0 <= crop[0] < crop[2] <= record["width"]
        and 0 <= crop[1] < crop[3] <= record["height"]
    )
    check(valid_crop, "crop_outside_source_dimensions")
    check(
        len(crop) == 4
        and [crop[2] - crop[0], crop[3] - crop[1]] == [encoding["width_px"], encoding["height_px"]],
        "encoded_dimensions_mismatch",
    )
    if plan is not None:
        check(
            plan["box"] == crop and plan["reason"] == encoding["reason"],
            "production_tile_plan_mismatch",
        )
    check((row is not None) != (quarantine is not None), "release_or_quarantine_accounting")
    if row is not None:
        check(
            row["image_id"] == image_id and row["material"] == record["material"],
            "retained_material_or_id_mismatch",
        )
        check(row["image_path"] == receipt["input_path"], "retained_input_path_mismatch")
        check(not record["geometry_parse_notes"], "retained_source_geometry_parse_problem")
        actual = Counter(str(box["type"]) for box in row["skeleton"]["defects"])
        check(
            dict(actual) == record["class_counts"] and bool(actual) != record["is_normal"],
            "retained_source_class_counts",
        )
        check(
            row["skeleton"]["verdict"] is None and row["expert_reviewed"] is False,
            "unsupported_diagnosis_or_expert_claim",
        )
    if quarantine is not None:
        check(quarantine["image_id"] == image_id, "quarantine_id_mismatch")
    is_alias = not stem(record["file_name"]).endswith("_" + str(record["info_id"]))
    classification = (
        "inconsistent_source_link"
        if violations
        else ("confirmed_original_filename_alias" if is_alias else "confirmed_direct_source_link")
    )
    return {
        "image_id": image_id,
        "passed": not violations,
        "classification": classification,
        "violations": violations,
        "source_label": {key: value for key, value in record.items() if key != "polygons"},
        "source_receipt": receipt,
        "encode_receipt": encoding,
        "production_tile_plan": plan,
        "release_membership": "retained" if row is not None else "quarantined",
        "quarantine_reason": quarantine.get("reason") if quarantine else None,
        "source_image_bytes_reopened": False,
        "tile_image_bytes_reopened": False,
        "annotation_semantics_expert_validated": False,
    }


def code_evidence(root):
    anchors = {
        "scripts/measure_tiling_geometry.py": [
            'image_id=int(info["id"])',
            'file_name=str(img.get("file_name")',
        ],
        "scripts/run_tiling.py": [
            "file_names[image_id] = r.file_name",
            "members = index_zip_members",
        ],
        "data/convert/encode_runner.py": [
            "fname = file_names.get(row.image_id)",
            "num = row.image_id.rsplit",
            "dst = args.out / row.modality / row.material",
        ],
        "data/convert/tiling.py": ["def plan_tile(", "x0 = xs[select_index", "tile = im.crop(box)"],
        "scripts/prepare_followup_data.py": [
            "candidates = members.get(Path(r.file_name).stem",
            'tile = original.convert("L").crop(tuple(plan["box"]))',
        ],
    }
    evidence = []
    for name, needles in anchors.items():
        path = Path(root) / name
        lines = path.read_text(encoding="utf-8").splitlines()
        hits = []
        for needle in needles:
            matched = [number for number, line in enumerate(lines, 1) if needle in line]
            if len(matched) != 1:
                raise ValueError(f"Production code evidence changed: {name}: {needle}")
            hits.append({"line": matched[0], "text": lines[matched[0] - 1].strip()})
        evidence.append({"path": name, "sha256": file_digest(path), "anchors": hits})
    return evidence
