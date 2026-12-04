"""Bind model predictions to visible boxes and existing rule-source rows."""

import csv
import math
from pathlib import Path
from evaluation.adapters_v14 import reference_parse, decode_line
from inspection.gradcam import is_empty_prediction

CLASSES = ("100", "2011", "301", "401")
NAMES = {"100": "균열", "2011": "기공", "301": "슬래그", "401": "융합불량"}


def prediction_evidence(text, metadata, rules_path):
    parsed = reference_parse(text, known_iso_codes=CLASSES, scoring_iso_codes=CLASSES)
    original, _ = decode_line(text)
    raw_defects = original.get("defects", []) if isinstance(original, dict) else []
    raw_indices = []
    for index, item in enumerate(raw_defects if isinstance(raw_defects, list) else []):
        try:
            key = (str(item["iso_code"]), *map(float, item["bbox_2d"]))
            raw_indices.append((index, key))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    w, h = int(metadata["width_px"]), int(metadata["height_px"])
    boxes = []
    invalid = 0
    for i, item in enumerate(parsed.kept):
        code, *box = item
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            invalid += 1
            continue
        x1, y1, x2, y2 = map(float, box)
        if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
            invalid += 1
            continue
        key = (str(code), x1, y1, x2, y2)
        original_index = next((index for index, value in raw_indices if value == key), None)
        raw_indices = [pair for pair in raw_indices if pair[0] != original_index]
        boxes.append(
            {
                "id": len(boxes) + 1,
                "defect_index": original_index,
                "code": str(code),
                "name": NAMES[str(code)],
                "bbox": [x1, y1, x2, y2],
            }
        )
    rules = []
    with Path(rules_path).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if (
                r["material"] == metadata["material"]
                and r["defect_code"] in {b["code"] for b in boxes}
                and r["scope"] == "active"
            ):
                rules.append(
                    {
                        k: r[k]
                        for k in [
                            "rule_id",
                            "defect_code",
                            "clause_id",
                            "source_doc",
                            "source_page",
                            "source_table_id",
                            "source_row_label",
                            "limit_expr",
                            "measure",
                            "aggregation",
                            "conditions",
                        ]
                    }
                )
    by_code = {c: [r for r in rules if r["defect_code"] == c] for c in CLASSES}
    for b in boxes:
        candidates = by_code[b["code"]]
        b["evidence"] = {
            "basis": "model_predicted_box_not_expert_annotation",
            "rule_candidates": candidates,
            "model_cited_candidates": [
                r["clause_id"] for r in candidates if r["clause_id"] in parsed.cited
            ],
            "candidate_link_reason": "Predicted class and known material only; not an explanation or applicability test.",
        }
        b["description"] = f"모델 표시 {b['id']}: {b['name']}, 좌표 {b['bbox']}"
    if parsed.outcome != "ok":
        parse_note = "응답 형식을 읽지 못해 결함 위치를 표시할 수 없습니다."
    elif invalid or parsed.dropped:
        parse_note = (
            f"읽을 수 없거나 영상 밖에 있는 표시 {invalid + parsed.dropped}개를 제외했습니다."
        )
    else:
        parse_note = None
    return {
        "boxes": boxes,
        "raw_model_text": text,
        "parse_outcome": parsed.outcome,
        "empty_defects_output": is_empty_prediction(text),
        "parse_reason": parsed.reason,
        "parse_note": parse_note,
        "model_cited_clauses": list(parsed.cited),
        "dropped_items": parsed.dropped,
        "invalid_geometry": invalid,
        "clause_errors": list(parsed.clause_error),
        "material": metadata["material"],
        "rule_candidates": rules,
        "expert_reviewed": False,
        "decision": "합부 판단 보류",
        "decision_reasons": ["두께·실치수·품질수준 미확보", "전문가 검수 없는 연구용 모델·기준표"],
        "coverage_note": "AL에 대응하는 기준이 등록돼 있지 않습니다."
        if metadata["material"] == "AL"
        else "표시한 조항은 적용 확정이 아닌 검토 후보입니다.",
        "confidence": None,
        "confidence_note": "보정된 확률을 산출하지 않아 신뢰도 수치를 표시하지 않습니다.",
        "empty_note": "표시할 수 있는 상자가 없습니다. 무결함·안전을 뜻하지 않습니다."
        if not boxes
        else None,
    }


def matching_prediction(text, code, reference_box, threshold=0.5):
    from evaluation.adapters_v14 import reference_parse

    parsed = reference_parse(text, known_iso_codes=CLASSES, scoring_iso_codes=CLASSES)
    a = reference_box
    for pred in parsed.kept:
        c, *b = pred
        if str(c) != str(code):
            continue
        inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )
        union = (
            max(0, a[2] - a[0]) * max(0, a[3] - a[1])
            + max(0, b[2] - b[0]) * max(0, b[3] - b[1])
            - inter
        )
        if union > 0 and inter / union >= threshold:
            return True
    return False


def control_box(box, width, height):
    x1, y1, x2, y2 = map(int, box)
    bw, bh = x2 - x1, y2 - y1
    for x, y in [(0, 0), (width - bw, 0), (0, height - bh), (width - bw, height - bh)]:
        b = [x, y, x + bw, y + bh]
        if min(x2, b[2]) <= max(x1, b[0]) or min(y2, b[3]) <= max(y1, b[1]):
            return b
    return None
