"""Check metadata, labels and rule-generated SFT targets from source receipts.

This CPU audit checks records. Original archive checks live in source_links.py.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import json
import math
from pathlib import Path, PurePosixPath
import re


CLASSES = {"100": "균열", "2011": "기공", "301": "슬래그", "401": "융합불량"}
META_KEYS = {
    "material",
    "thickness_mm",
    "px_per_mm",
    "quality_level",
    "rule_set",
    "expert_reviewed",
}
NORMAL_PREFIX = "주석상 결함 상자가 없다. 결함이 없거나 안전하다는 보증은 아니다."
CLAUSE_RE = re.compile(r"KRA27-[A-Za-z0-9-]+")
OBSERVATION_RE = re.compile(r"ISO 6520-1 코드 (\d+)\) (\d+)개")
LOCATION_RE = re.compile(
    r"(상단|중단|하단) (왼쪽|가운데|오른쪽)에 (균열|기공|슬래그|융합불량) (\d+)개"
)


from followup_core import hashing

digest_json = hashing.json_digest
file_digest = hashing.file_digest


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class Findings:
    def __init__(self):
        self.counts = Counter()
        self.examples = defaultdict(list)

    def require(self, condition, code, image_id=None, detail=None):
        if condition:
            return
        self.counts[code] += 1
        if len(self.examples[code]) < 12:
            self.examples[code].append({"image_id": image_id, "detail": detail})

    def result(self):
        return {
            "passed": not self.counts,
            "violation_counts": dict(self.counts),
            "violation_examples": dict(self.examples),
        }


def code_counts(row):
    return Counter(str(box["type"]) for box in row["skeleton"]["defects"])


def training_weight_contract(rows, cap=4.0):
    """Recount image prevalence independently; validation/test rows cannot fit it."""
    train = [row for row in rows if row["split"] == "train"]
    if not train:
        raise ValueError("No training rows")
    prevalence = Counter()
    labels = {}
    for row in train:
        label_set = set(code_counts(row)) or {"normal"}
        labels[row["image_id"]] = label_set
        prevalence.update(label_set)
    reference = max(prevalence.values())
    unscaled = {key: min(cap, (reference / count) ** 0.5) for key, count in prevalence.items()}
    maximum_per_image = {
        key: max(unscaled[label] for label in label_set) for key, label_set in labels.items()
    }
    normalizer = math.fsum(maximum_per_image.values()) / len(train)
    return (
        {key: weight / normalizer for key, weight in maximum_per_image.items()},
        {"counts": dict(prevalence), "raw": unscaled, "normalizer": normalizer, "cap": cap},
    )


def normalized_rule(rule):
    return (
        rule["rule_id"],
        rule["clause_id"],
        str(rule["defect_code"]),
        Decimal(str(rule["thickness_min"])),
        None if rule.get("thickness_max") in (None, "") else Decimal(str(rule["thickness_max"])),
    )


def audit_one(row, receipt, rules, findings):
    image_id = row["image_id"]
    skeleton = row["skeleton"]
    boxes = skeleton["defects"]
    counts = code_counts(row)
    meta = row["input_metadata"]
    text = row["target_text"]
    material = row["material"]
    check = lambda ok, code, detail=None: findings.require(ok, code, image_id, detail)
    check(material in ("ST", "AL"), "unknown_material")
    check(row["client"] in ("C1", "C2", "C3"), "unknown_client")
    check((row["client"] == "C3") == (material == "AL"), "client_material_mapping")
    check(set(meta) == META_KEYS, "metadata_field_contract", sorted(set(meta) - META_KEYS))
    check(meta.get("material") == material, "metadata_material_mismatch")
    check(
        all(meta.get(key) is None for key in ("thickness_mm", "px_per_mm", "quality_level")),
        "unmeasured_physical_metadata",
    )
    check(
        meta.get("rule_set") == ("KR-RULES-P2-pilot" if material == "ST" else None),
        "material_rule_set_mismatch",
    )
    check(
        row.get("expert_reviewed") is False and meta.get("expert_reviewed") is False,
        "expert_review_claim",
    )
    check(
        skeleton.get("verdict") is None and skeleton.get("verdict_mode") == "clause_only",
        "unsupported_verdict",
    )
    check(row["coord_space"] == "ABS_ORIG", "coordinate_contract")
    width, height = row["width_px"], row["height_px"]
    check(width > 0 and height > 0, "invalid_dimensions")
    positions = Counter()
    for box in boxes:
        code = str(box["type"])
        check(code in CLASSES, "unknown_defect_class", code)
        coords = box["bbox_px"]
        valid = (
            len(coords) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in coords)
            and 0 <= coords[0] < coords[2] <= width
            and 0 <= coords[1] < coords[3] <= height
        )
        check(valid, "invalid_box")
        check(box.get("size_mm") is None, "invented_physical_size")
        if valid and code in CLASSES:
            x = min(2, int((coords[0] + coords[2]) * 3 // (2 * width)))
            y = min(2, int((coords[1] + coords[3]) * 3 // (2 * height)))
            positions[
                (("상단", "중단", "하단")[y], ("왼쪽", "가운데", "오른쪽")[x], CLASSES[code])
            ] += 1
    if boxes:
        prefix = re.match(r"^상자 중심을 기준으로 (.+?)가 표시된다\.", text)
        described = Counter()
        if prefix:
            for vertical, horizontal, name, number in LOCATION_RE.findall(prefix.group(1)):
                described[(vertical, horizontal, name)] += int(number)
        check(prefix is not None and described == positions, "location_target_mismatch")
        observations = Counter()
        for code, count in OBSERVATION_RE.findall(text):
            observations[code] += int(count)
        check(observations == counts, "class_count_target_mismatch")
        check(
            ("합부 판정은 내리지 않는다." in text or "합부 판정을 싣지 않는다." in text),
            "missing_abstention_text",
        )
    else:
        check(text.startswith(NORMAL_PREFIX), "normal_safety_caveat_missing")
        check(not OBSERVATION_RE.search(text), "defect_claim_in_normal_target")
    check(
        not re.search(r"(?:합격|불합격|적합|부적합|안전)(?:합니다|입니다|으로 판정)", text),
        "unsupported_assertive_verdict_text",
    )
    applicable = [
        rule
        for rule in rules
        if rule.get("canonical", "").lower() == "true"
        and rule.get("scope") == "active"
        and rule["material"] == material
        and rule.get("inspection_method") == "RT"
        and rule["defect_code"] in counts
    ]
    expected_rules = sorted(map(normalized_rule, applicable), key=lambda item: item[0])
    actual_rules = sorted(
        map(normalized_rule, skeleton["candidate_rules"]), key=lambda item: item[0]
    )
    check(actual_rules == expected_rules, "candidate_rule_source_mismatch")
    expected_clauses = sorted({rule["clause_id"] for rule in applicable})
    check(skeleton["clauses"] == expected_clauses, "clause_set_mismatch")
    check(set(CLAUSE_RE.findall(text)) == set(expected_clauses), "target_clause_mismatch")
    missing = set(counts) - {rule["defect_code"] for rule in applicable}
    actual_missing = {str(record["code"]) for record in skeleton["uncited_codes"]}
    check(missing == actual_missing, "uncited_codes_mismatch")
    if material == "AL":
        check(
            not applicable and not skeleton["clauses"] and not skeleton["candidate_rules"],
            "al_rule_leak",
        )
        check(
            all(record["reason"] == "material_not_covered" for record in skeleton["uncited_codes"]),
            "al_missing_rule_reason",
        )
        if boxes:
            check(
                "이 재질에 대응되는 조항이 현 허용치 표에 없어" in text, "al_scope_caveat_missing"
            )
    if receipt is None:
        check(False, "missing_source_receipt")
        return
    check(
        receipt["input_path"].replace("\\", "/") == row["image_path"].replace("\\", "/"),
        "source_input_path_mismatch",
    )
    numeric_id = image_id.split(":")[-1]
    check(
        PurePosixPath(row["image_path"].replace("\\", "/")).stem == numeric_id,
        "path_image_id_mismatch",
    )
    # info.id and image_data.file_name are independent identifiers in the source.
    # A differing numeric suffix is an observed alias, not proof of a wrong image.
    check(
        PurePosixPath(receipt["original_image_member"]).stem.startswith(f"RT_{material}_"),
        "source_member_material_mismatch",
    )
    check(
        f"RT{material}_" in receipt["label_archive"]
        and f"RT{material}_" in receipt["original_image_archive"],
        "source_archive_material_mismatch",
    )
    check(("정상" in receipt["label_archive"]) == (not boxes), "source_normal_label_mismatch")
    crop = receipt["crop"]
    check(
        len(crop) == 4 and crop[2] - crop[0] == width and crop[3] - crop[1] == height,
        "source_crop_dimensions_mismatch",
    )
    if boxes:
        check(crop[:2] == [0, 0], "untranslated_source_crop")
    for key in ("input_sha256", "original_member_sha256"):
        check(bool(re.fullmatch(r"[0-9a-f]{64}", receipt[key])), "source_digest_format", key)
    check(
        receipt.get("original_annotation_matches_previous") is True,
        "source_annotation_receipt_mismatch",
    )


def prompt_boundary_probe(source_path, rows):
    """Execute only the trusted input_prompt definition, without importing torch.

    Gold/input perturbations test the actual saved function, not a reimplementation.
    This is a bounded metadata contract check, not visual contribution evidence.
    """
    source = Path(source_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "input_prompt"
    ]
    if len(functions) != 1:
        raise ValueError("Expected exactly one input_prompt definition")
    namespace = {"json": json}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source_path), "exec"), namespace)
    prompt = namespace["input_prompt"]
    selected = {}
    for row in rows:
        signature = (
            row["material"],
            row["client"],
            tuple(sorted(code_counts(row))),
            row["width_px"],
            row["height_px"],
        )
        selected.setdefault(signature, row)
    errors = []
    for row in selected.values():
        actual = prompt("AUDIT_BASE", row, True)
        poisoned = deepcopy(row)
        poisoned.update(
            skeleton={"defects": ["SENTINEL_GOLD"]},
            target_text="SENTINEL_GOLD",
            split="SENTINEL_GOLD",
            client="SENTINEL_GOLD",
            image_id="SENTINEL_GOLD",
            component_id="SENTINEL_GOLD",
            provenance_group="SENTINEL_GOLD",
            loss_weight=987654,
        )
        poisoned["input_metadata"].update(
            defects="SENTINEL_GOLD", target_text="SENTINEL_GOLD", expert_reviewed="SENTINEL_GOLD"
        )
        if prompt("AUDIT_BASE", poisoned, True) != actual or "SENTINEL_GOLD" in actual:
            errors.append({"image_id": row["image_id"], "reason": "gold_fields_affect_user_prompt"})
        changed = deepcopy(row)
        changed["input_metadata"]["material"] = "AL" if row["material"] == "ST" else "ST"
        if prompt("AUDIT_BASE", changed, True) == actual:
            errors.append({"image_id": row["image_id"], "reason": "provided_material_ignored"})
        metadata = json.loads(actual.split("제공된 검사 정보: ", 1)[1].split("\n", 1)[0])
        expected = {
            "material": row["material"],
            "width_px": row["width_px"],
            "height_px": row["height_px"],
            **{
                key: row["input_metadata"].get(key)
                for key in ("thickness_mm", "px_per_mm", "quality_level", "rule_set")
            },
        }
        if metadata != expected:
            errors.append({"image_id": row["image_id"], "reason": "metadata_payload_mismatch"})
    return {
        "passed": not errors,
        "representative_contracts": len(selected),
        "errors": errors,
        "source_sha256": file_digest(source_path),
        "claim": "Actual prompt function ignores perturbed gold fields; no model inference performed.",
    }


def audit_contract(
    rows,
    receipts,
    ready,
    rules,
    quarantine,
    near_edges,
    protocol=None,
    lengths=None,
    encode_receipts=None,
):
    findings = Findings()
    by_id = {row["image_id"]: row for row in rows}
    receipt_by_id = {row["image_id"]: row for row in receipts}
    excluded = {row["image_id"]: row for row in quarantine}
    encoded = (
        {row["image_id"]: row for row in encode_receipts} if encode_receipts is not None else None
    )
    if encoded is not None:
        findings.require(len(encoded) == len(encode_receipts), "duplicate_prior_encode_id")
    findings.require(len(by_id) == len(rows), "duplicate_image_id")
    findings.require(len(receipt_by_id) == len(receipts), "duplicate_receipt_id")
    findings.require(len(excluded) == len(quarantine), "duplicate_quarantine_id")
    findings.require(not set(by_id) & set(excluded), "quarantine_reintroduced")
    findings.require(len(by_id) + len(excluded) == ready["source_rows"], "source_count_accounting")
    findings.require(len(rows) == ready["retained_rows"], "retained_count_accounting")
    findings.require(set(receipt_by_id) <= set(by_id) | set(excluded), "unaccounted_receipt")
    split_maps = {kind: defaultdict(set) for kind in ("component", "provenance", "member", "input")}
    original_exposure = defaultdict(Counter)
    support = defaultdict(Counter)
    distribution = Counter()
    unique_inputs = Counter()
    filename_aliases = []
    boxes = 0
    for row in rows:
        image_id, split = row["image_id"], row["split"]
        findings.require(split in ("train", "val", "eval"), "invalid_split", image_id)
        try:
            audit_one(row, receipt_by_id.get(image_id), rules, findings)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            findings.require(False, "malformed_row_contract", image_id, str(error))
            continue
        split_maps["component"][row["component_id"]].add(split)
        split_maps["provenance"][row["provenance_group"]].add(split)
        if image_id in receipt_by_id:
            receipt = receipt_by_id[image_id]
            split_maps["member"][receipt["original_member_sha256"]].add(split)
            split_maps["input"][receipt["input_sha256"]].add(split)
            unique_inputs[receipt["input_sha256"]] += 1
            encoded_match = None
            if encoded is not None:
                prior = encoded.get(image_id, {})
                encoded_match = (
                    prior.get("rel_path") == receipt["input_path"]
                    and prior.get("sha256") == receipt["input_sha256"]
                    and prior.get("box") == receipt["crop"]
                    and prior.get("width_px") == row["width_px"]
                    and prior.get("height_px") == row["height_px"]
                )
                findings.require(encoded_match, "prior_encode_receipt_mismatch", image_id)
            if not PurePosixPath(receipt["original_image_member"]).stem.endswith(
                "_" + image_id.split(":")[-1]
            ):
                filename_aliases.append(
                    {
                        "image_id": image_id,
                        "original_image_member": receipt["original_image_member"],
                        "prior_encode_receipt_matched": encoded_match,
                        "original_label_filename_link_reopened": False,
                    }
                )
        original_exposure[split].update([row["original_split"]])
        support[f"{split}:{row['client']}"].update(set(code_counts(row)) or {"normal"})
        distribution[split] += 1
        boxes += len(row["skeleton"]["defects"])
    for kind, mapping in split_maps.items():
        for identity, splits in mapping.items():
            findings.require(len(splits) == 1, "cross_split_" + kind, detail=identity)
    findings.require(
        all(count == 1 for count in unique_inputs.values()), "retained_exact_input_duplicates"
    )
    for edge in near_edges:
        a, b = by_id.get(edge["a_id"]), by_id.get(edge["b_id"])
        findings.require(a is not None and b is not None, "near_edge_unknown_id")
        if a and b:
            findings.require(
                a["split"] == b["split"] and a["component_id"] == b["component_id"],
                "near_edge_not_grouped",
                edge["a_id"],
                edge["b_id"],
            )
    weights, policy = training_weight_contract(rows)
    findings.require(policy["counts"] == ready["weights"]["counts"], "weight_fit_counts_mismatch")
    findings.require(ready["weights"]["cap"] == 4.0, "weight_cap_changed")
    for row in rows:
        expected = weights.get(row["image_id"], 1.0)
        actual = row["loss_weight"]
        findings.require(
            isinstance(actual, (int, float))
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10),
            "loss_weight_mismatch",
            row["image_id"],
            {"actual": actual, "expected": expected},
        )
    for split, count in distribution.items():
        findings.require(
            ready["distribution"][split]["images"] == count, "reported_split_count_mismatch"
        )
    if protocol is not None:
        body = {key: value for key, value in protocol.items() if key != "sha256"}
        findings.require(digest_json(body) == protocol["sha256"], "protocol_digest_mismatch")
        for client, ids in protocol["train_ids"].items():
            expected = {
                row["image_id"]
                for row in rows
                if row["split"] == "train" and row["client"] == client
            }
            findings.require(
                len(ids) == len(set(ids)) and set(ids) == expected,
                "protocol_train_membership",
                detail=client,
            )
        findings.require(
            set(protocol["train_ids"]) == {"C1", "C2", "C3"}, "protocol_missing_client"
        )
        selection = protocol["validation_selection"]
        selected_ids = [record["image_id"] for record in selection]
        findings.require(
            len(selected_ids) == len(set(selected_ids)), "duplicate_validation_selection"
        )
        strata = Counter(
            row["client"] + ":" + ("+".join(sorted(code_counts(row))) or "normal")
            for row in rows
            if row["split"] == "val"
        )
        sampled = Counter(record["stratum"] for record in selection)
        findings.require(set(strata) == set(sampled), "validation_stratum_missing")
        for record in selection:
            row = by_id.get(record["image_id"])
            expected = (
                row["client"] + ":" + ("+".join(sorted(code_counts(row))) or "normal")
                if row
                else None
            )
            findings.require(
                row is not None and row["split"] == "val" and record["stratum"] == expected,
                "validation_membership_or_stratum",
                record["image_id"],
            )
            findings.require(
                record["population"] == strata[record["stratum"]]
                and record["sample"] == sampled[record["stratum"]],
                "validation_population_weight",
            )
        final = [record["image_id"] for record in protocol["final_evaluation"]["selection"]]
        findings.require(
            len(final) == len(set(final))
            and set(final) == {row["image_id"] for row in rows if row["split"] == "eval"},
            "protocol_final_test_membership",
        )
        if "image_manifest" in protocol:
            manifest = {record["image_id"]: record for record in protocol["image_manifest"]}
            needed = (
                set(selected_ids)
                | set(final)
                | {row["image_id"] for row in rows if row["split"] == "train"}
            )
            findings.require(
                len(manifest) == len(protocol["image_manifest"]) and set(manifest) == needed,
                "protocol_image_manifest_membership",
            )
            for image_id, record in manifest.items():
                receipt = receipt_by_id.get(image_id, {})
                findings.require(
                    record.get("path") == receipt.get("input_path")
                    and record.get("sha256") == receipt.get("input_sha256"),
                    "protocol_image_manifest_receipt",
                    image_id,
                )
        if lengths is not None:
            lengths_by_id = {record["image_id"]: record for record in lengths}
            findings.require(
                len(lengths) == len(lengths_by_id) and set(lengths_by_id) == set(by_id),
                "token_ledger_membership",
            )
            totals = Counter()
            for row in rows:
                record = lengths_by_id.get(row["image_id"], {})
                findings.require(
                    record.get("client") == row["client"] and record.get("split") == row["split"],
                    "token_ledger_metadata",
                    row["image_id"],
                )
                findings.require(
                    type(record.get("tokens")) is int and record["tokens"] > 0,
                    "invalid_target_token_count",
                    row["image_id"],
                )
                if row["split"] == "train":
                    totals[row["client"]] += record.get("tokens", 0)
            findings.require(
                dict(totals) == protocol["config"]["expected_tokens"],
                "protocol_target_token_accounting",
            )
    return {
        **findings.result(),
        "checked_rows": len(rows),
        "checked_boxes": boxes,
        "split_counts": dict(distribution),
        "class_client_support": dict(support),
        "prior_split_membership": dict(original_exposure),
        "independent_weight_fit": policy,
        "source_receipt_rows": len(receipts),
        "quarantined_rows": len(quarantine),
        "source_filename_id_aliases": filename_aliases,
        "prior_encode_receipts_checked": len(rows) if encoded is not None else 0,
        "known_near_edges_checked_as_metadata": len(near_edges),
        "expert_review_available": False,
        "expert_review_required_to_pass_this_contract": False,
        "not_claimed": [
            "Expert or field validation",
            "Diagnostic correctness of original labels",
            "Exhaustive near-duplicate independence",
            "New unseen external test data",
            "Synthetic image generation",
            "Improved recall or F1",
            "All Appendix gaps resolved",
        ],
        "limits": [
            "Source archives and image bytes were not reopened in this metadata-only audit.",
            "Rule candidates are checked against the pilot CSV, not against a new expert interpretation.",
            "Rule-generated target wording is not an expert-authored diagnosis.",
            "Source info.id may differ from the image filename; aliases are reported, not silently rejected or relabelled.",
            "Known near-edge membership is checked; unproposed or large-shift similarity remains open.",
            "Historical eval/val reuse remains visible; this partition is developmental.",
        ],
    }
