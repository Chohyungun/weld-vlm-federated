import json
from pathlib import Path
from inspection.evidence import prediction_evidence, matching_prediction, control_box

RULES = Path(__file__).resolve().parents[1] / "corpus/rules/limits_v2_pilot.csv"


def text(boxes):
    return json.dumps(
        {"defects": boxes, "verdict": "판정불가", "cited_clauses": []}, ensure_ascii=False
    )


def test_al_has_no_invented_standard_or_confidence():
    r = prediction_evidence(
        text([{"iso_code": "100", "bbox_2d": [0, 0, 20, 20]}]),
        {"width_px": 1280, "height_px": 720, "material": "AL"},
        RULES,
    )
    assert (
        r["boxes"]
        and not r["rule_candidates"]
        and r["confidence"] is None
        and not r["expert_reviewed"]
    )
    assert r["decision"] == "합부 판단 보류"


def test_empty_detection_is_not_safe_or_pass():
    r = prediction_evidence(text([]), {"width_px": 1280, "height_px": 720, "material": "ST"}, RULES)
    assert "무결함·안전을 뜻하지" in r["empty_note"]


def test_same_class_iou_required_for_intervention_retention():
    t = text([{"iso_code": "100", "bbox_2d": [0, 0, 20, 20]}])
    assert matching_prediction(t, "100", [0, 0, 20, 20])
    assert not matching_prediction(t, "2011", [0, 0, 20, 20])
    assert not matching_prediction(t, "100", [100, 100, 120, 120])


def test_equal_area_control_not_overlapping_and_full_image_is_uninformative():
    b = control_box([0, 0, 20, 20], 100, 100)
    assert b == [80, 0, 100, 20]
    assert control_box([0, 0, 100, 100], 100, 100) is None


def test_raw_defect_index_survives_rejected_items_and_invalid_output_is_visible():
    t = text(
        [
            {"iso_code": "100", "bbox_2d": [0, 0, 0, 20]},
            {"iso_code": "2011", "bbox_2d": [10, 10, 20, 20]},
        ]
    )
    r = prediction_evidence(t, {"width_px": 100, "height_px": 100, "material": "ST"}, RULES)
    assert r["boxes"][0]["id"] == 1 and r["boxes"][0]["defect_index"] == 1
    assert r["dropped_items"] == 1 and r["parse_note"]
    failed = prediction_evidence(
        "not json", {"width_px": 100, "height_px": 100, "material": "ST"}, RULES
    )
    assert failed["parse_outcome"] == "record_fail" and failed["parse_note"] and not failed["boxes"]


def test_rule_candidates_are_not_silently_presented_as_model_citations():
    t = json.dumps(
        {
            "defects": [{"iso_code": "2011", "bbox_2d": [10, 10, 20, 20]}],
            "verdict": "판정불가",
            "cited_clauses": [],
        }
    )
    r = prediction_evidence(t, {"width_px": 100, "height_px": 100, "material": "ST"}, RULES)
    assert r["boxes"][0]["evidence"]["rule_candidates"]
    assert r["boxes"][0]["evidence"]["model_cited_candidates"] == []
