"""Inject mistakes into independent release checks without modifying training data."""

from pathlib import Path

import pytest

from followup_quality.contracts import (
    Findings,
    audit_contract,
    audit_one,
    digest_json,
    prompt_boundary_probe,
    training_weight_contract,
)


def rule(code="2011"):
    return {
        "rule_id": "KRA27-T15-01",
        "clause_id": "KRA27-T15",
        "defect_code": code,
        "thickness_min": "0",
        "thickness_max": "10.01",
        "canonical": "true",
        "scope": "active",
        "material": "ST",
        "inspection_method": "RT",
    }


def row(number=1, split="train", normal=False, material="ST"):
    boxes = [] if normal else [{"type": "2011", "bbox_px": [10, 10, 20, 20], "size_mm": None}]
    r = rule()
    candidates = [
        {
            key: r[key]
            for key in ("rule_id", "clause_id", "defect_code", "thickness_min", "thickness_max")
        }
    ]
    target = (
        "주석상 결함 상자가 없다. 결함이 없거나 안전하다는 보증은 아니다. 인용할 허용치 조항이 없다."
        if normal
        else "상자 중심을 기준으로 상단 왼쪽에 기공 1개가 표시된다. "
        "방사선투과 영상에서 기공(ISO 6520-1 코드 2011) 1개가 관찰된다. "
        "KRA27-T15 기준. 모재 두께와 화소당 실치수 정보가 없어 치수 기준의 합부 판정은 내리지 않는다."
    )
    if material == "AL" and not normal:
        target = target.replace(
            "KRA27-T15 기준.",
            "이 재질에 대응되는 조항이 현 허용치 표에 없어 대응 조항을 특정하지 않는다.",
        )
    return {
        "image_id": f"aihub71761:{number}",
        "image_path": f"data/interim/tiles_v1/RT/{material}/{number}.jpg",
        "client": "C3" if material == "AL" else "C1",
        "split": split,
        "original_split": "train",
        "material": material,
        "width_px": 100,
        "height_px": 100,
        "coord_space": "ABS_ORIG",
        "provenance_group": f"g{number}",
        "component_id": f"aihub71761:{number}",
        "expert_reviewed": False,
        "input_metadata": {
            "material": material,
            "thickness_mm": None,
            "px_per_mm": None,
            "quality_level": None,
            "rule_set": "KR-RULES-P2-pilot" if material == "ST" else None,
            "expert_reviewed": False,
        },
        "skeleton": {
            "defects": boxes,
            "verdict": None,
            "verdict_mode": "clause_only",
            "clauses": ["KRA27-T15"] if boxes and material == "ST" else [],
            "candidate_rules": candidates if boxes and material == "ST" else [],
            "uncited_codes": [{"code": "2011", "reason": "material_not_covered"}]
            if boxes and material == "AL"
            else [],
        },
        "target_text": target,
        "loss_weight": 1.0,
    }


def receipt(r):
    number = r["image_id"].split(":")[-1]
    label = "결함_2. 기공" if r["skeleton"]["defects"] else "정상"
    material = r["material"]
    return {
        "image_id": r["image_id"],
        "input_path": r["image_path"],
        "original_image_member": f"/RT_{material}_00_{number}.jpg",
        "original_image_archive": f"Training__TS_RT{material}_{label}.zip",
        "label_archive": f"TL_RT{material}_{label}.zip",
        "crop": [0, 0, 100, 100],
        "input_sha256": f"{int(number):064x}",
        "original_member_sha256": f"{int(number) + 100:064x}",
        "original_annotation_matches_previous": True,
    }


def check(r, rec=None):
    findings = Findings()
    audit_one(r, receipt(r) if rec is None else rec, [rule()], findings)
    return findings.result()


@pytest.mark.parametrize(
    "normal,material", [(False, "ST"), (True, "ST"), (False, "AL"), (True, "AL")]
)
def test_valid_normal_and_material_contracts(normal, material):
    assert check(row(normal=normal, material=material))["passed"]


@pytest.mark.parametrize(
    "mutation,expected",
    [
        (lambda r: r["input_metadata"].update(thickness_mm=10), "unmeasured_physical_metadata"),
        (lambda r: r["input_metadata"].update(target_text="GOLD"), "metadata_field_contract"),
        (lambda r: r["input_metadata"].update(material="AL"), "metadata_material_mismatch"),
        (lambda r: r["skeleton"].update(verdict="pass"), "unsupported_verdict"),
        (lambda r: r.update(expert_reviewed=True), "expert_review_claim"),
        (lambda r: r["skeleton"]["defects"][0].update(size_mm=4), "invented_physical_size"),
        (lambda r: r["skeleton"]["defects"][0].update(bbox_px=[10, 10, 200, 20]), "invalid_box"),
        (
            lambda r: r.update(
                target_text=r["target_text"].replace("기공 1개가 표시", "기공 2개가 표시")
            ),
            "location_target_mismatch",
        ),
        (
            lambda r: r.update(target_text=r["target_text"].replace("2011) 1개", "2011) 2개")),
            "class_count_target_mismatch",
        ),
        (
            lambda r: r.update(target_text=r["target_text"] + " 합격입니다."),
            "unsupported_assertive_verdict_text",
        ),
        (
            lambda r: r["skeleton"]["candidate_rules"][0].update(thickness_max="25"),
            "candidate_rule_source_mismatch",
        ),
    ],
)
def test_injected_contract_errors_are_rejected(mutation, expected):
    r = row()
    mutation(r)
    assert expected in check(r)["violation_counts"]


def test_source_relation_is_not_inferred_from_row_alone():
    r = row()
    rec = receipt(r)
    rec.update(
        input_path="different.jpg",
        original_image_member="/RT_AL_00_999.jpg",
        crop=[10, 0, 110, 100],
    )
    errors = check(r, rec)["violation_counts"]
    assert {
        "source_input_path_mismatch",
        "source_member_material_mismatch",
        "untranslated_source_crop",
    } <= set(errors)


def test_al_does_not_inherit_st_rules():
    r = row(material="AL")
    r["skeleton"]["candidate_rules"] = row()["skeleton"]["candidate_rules"]
    r["skeleton"]["clauses"] = ["KRA27-T15"]
    assert "al_rule_leak" in check(r)["violation_counts"]


def test_weight_fit_uses_images_and_train_only_with_max_for_multilabel():
    rows = [row(i, normal=True) for i in range(1, 5)] + [row(5), row(6)]
    rows[-1]["skeleton"]["defects"].append(
        {"type": "401", "bbox_px": [30, 30, 40, 40], "size_mm": None}
    )
    rows[-2]["skeleton"]["defects"] *= 10
    expected, policy = training_weight_contract(rows)
    assert policy["counts"] == {"normal": 4, "2011": 2, "401": 1}
    assert policy["raw"]["401"] == 2
    assert expected["aihub71761:6"] * policy["normalizer"] == 2  # maximum, not sum
    augmented = rows + [row(i, split="val") for i in range(100, 200)]
    assert training_weight_contract(augmented) == (expected, policy)


def bundle():
    rows = [row(1), row(2, normal=True), row(3, split="val"), row(4, split="eval")]
    weights, policy = training_weight_contract(rows)
    for r in rows:
        r["loss_weight"] = weights.get(r["image_id"], 1)
    ready = {
        "source_rows": 4,
        "retained_rows": 4,
        "weights": policy,
        "distribution": {"train": {"images": 2}, "val": {"images": 1}, "eval": {"images": 1}},
    }
    p = {
        "train_ids": {"C1": ["aihub71761:1", "aihub71761:2"], "C2": [], "C3": []},
        "validation_selection": [
            {"image_id": "aihub71761:3", "stratum": "C1:2011", "population": 1, "sample": 1}
        ],
        "final_evaluation": {"selection": [{"image_id": "aihub71761:4"}]},
        "config": {"expected_tokens": {"C1": 20}},
    }
    p["sha256"] = digest_json(p)
    lengths = [
        {"image_id": r["image_id"], "client": r["client"], "split": r["split"], "tokens": 10}
        for r in rows
    ]
    return rows, list(map(receipt, rows)), ready, p, lengths


def test_full_metadata_contract_and_injected_split_leakage():
    rows, recs, ready, protocol, lengths = bundle()
    assert audit_contract(rows, recs, ready, [rule()], [], [], protocol, lengths)["passed"]
    recs[-1]["original_member_sha256"] = recs[0]["original_member_sha256"]
    result = audit_contract(rows, recs, ready, [rule()], [], [], protocol, lengths)
    assert "cross_split_member" in result["violation_counts"]


def test_val_reintroduced_into_training_is_caught_even_with_valid_protocol_hash():
    rows, recs, ready, protocol, lengths = bundle()
    protocol["train_ids"]["C1"].append("aihub71761:3")
    protocol["sha256"] = digest_json({k: v for k, v in protocol.items() if k != "sha256"})
    result = audit_contract(rows, recs, ready, [rule()], [], [], protocol, lengths)
    assert "protocol_train_membership" in result["violation_counts"]


def test_token_ledger_metadata_and_loss_weight_fail_closed():
    rows, recs, ready, protocol, lengths = bundle()
    rows[0]["loss_weight"] = 0.5
    lengths[0]["split"] = "val"
    result = audit_contract(rows, recs, ready, [rule()], [], [], protocol, lengths)
    assert {"loss_weight_mismatch", "token_ledger_metadata"} <= set(result["violation_counts"])


def test_source_filename_alias_requires_no_invented_equal_id_and_checks_encode_binding():
    rows, recs, ready, protocol, lengths = bundle()
    recs[0]["original_image_member"] = "/RT_ST_00_999.jpg"
    encodes = [
        {
            "image_id": r["image_id"],
            "rel_path": r["input_path"],
            "sha256": r["input_sha256"],
            "box": r["crop"],
            "width_px": 100,
            "height_px": 100,
        }
        for r in recs
    ]
    result = audit_contract(rows, recs, ready, [rule()], [], [], protocol, lengths, encodes)
    assert result["passed"]
    assert result["source_filename_id_aliases"][0]["prior_encode_receipt_matched"] is True
    encodes[0]["box"] = [1, 0, 101, 100]
    result = audit_contract(rows, recs, ready, [rule()], [], [], protocol, lengths, encodes)
    assert "prior_encode_receipt_mismatch" in result["violation_counts"]


def test_protocol_image_hash_swap_is_rejected_without_opening_images():
    rows, recs, ready, protocol, lengths = bundle()
    protocol["image_manifest"] = [
        {"image_id": r["image_id"], "path": r["input_path"], "sha256": r["input_sha256"]}
        for r in recs
    ]
    protocol["image_manifest"][0]["sha256"] = recs[1]["input_sha256"]
    protocol["sha256"] = digest_json({k: v for k, v in protocol.items() if k != "sha256"})
    result = audit_contract(rows, recs, ready, [rule()], [], [], protocol, lengths)
    assert "protocol_image_manifest_receipt" in result["violation_counts"]


def test_actual_prompt_boundary_ignores_gold_and_unknown_metadata(tmp_path):
    source = Path(__file__).resolve().parents[1] / "vlm/followup_supervision.py"
    probe = prompt_boundary_probe(source, [row(), row(2, normal=True), row(3, material="AL")])
    assert probe["passed"] and probe["representative_contracts"] == 3
    text = source.read_text(encoding="utf-8")
    import ast

    tree = ast.parse(text)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "input_prompt"
    )
    function.body.insert(0, ast.parse("base = base + row['target_text']").body[0])
    text = ast.unparse(ast.fix_missing_locations(tree))
    malicious = tmp_path / "leaky_prompt.py"
    malicious.write_text(text, encoding="utf-8")
    result = prompt_boundary_probe(malicious, [row()])
    assert not result["passed"]
    assert result["errors"][0]["reason"] == "gold_fields_affect_user_prompt"
