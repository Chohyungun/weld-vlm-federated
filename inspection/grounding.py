"""Check saved occlusion records against the exact image and displayed response.

These checks establish record consistency, not expert validation or causal proof.
"""

import math

from inspection.evidence import control_box, matching_prediction


def bound_record(record, *, image_id, input_sha, generation, boxes, width, height):
    if not isinstance(record, dict) or record.get("image_id") != image_id:
        raise ValueError("Grounding image mismatch")
    if record.get("input_sha256") != input_sha:
        raise ValueError("Grounding input checksum mismatch")
    baseline = record.get("baseline", {})
    if baseline.get("image_id") != image_id or baseline.get("text") != generation["text"]:
        raise ValueError("Grounding baseline differs from displayed response")
    checks = record.get("checks")
    if not isinstance(checks, list):
        raise ValueError("Invalid grounding checks")
    if not checks:
        if boxes or record.get("status") != "no_valid_predicted_boxes_not_a_pass":
            raise ValueError("Missing grounding checks for predicted boxes")
        return {
            "image_id": image_id,
            "checks": [],
            "status": "no_valid_predicted_boxes_not_a_pass",
            "note": "유효한 예측 상자가 없어 영역 가림 비교를 하지 못했습니다. 검사를 통과했다는 뜻은 아닙니다.",
        }
    known = {(b["id"], b["code"], tuple(b["bbox"])) for b in boxes}
    clean = []
    seen = set()
    for check in checks:
        b = check.get("box", {})
        key = (b.get("id"), b.get("code"), tuple(b.get("bbox", [])))
        if key not in known or key in seen:
            raise ValueError("Grounding box differs from displayed prediction")
        seen.add(key)
        box = list(map(int, b["bbox"]))
        result = {"box": {k: b[k] for k in ("id", "code", "bbox")}}
        if check.get("status"):
            if (
                check["status"] != "no_nonoverlapping_equal_area_control"
                or control_box(box, width, height) is not None
            ):
                raise ValueError("Unsupported grounding status")
            result["status"] = check["status"]
            clean.append(result)
            continue
        control = check.get("control_box")
        if (
            not isinstance(control, list)
            or len(control) != 4
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in control)
        ):
            raise ValueError("Invalid control region")
        x1, y1, x2, y2 = control
        if (
            not 0 <= x1 < x2 <= width
            or not 0 <= y1 < y2 <= height
            or (x2 - x1) * (y2 - y1) != (box[2] - box[0]) * (box[3] - box[1])
            or (min(x2, box[2]) > max(x1, box[0]) and min(y2, box[3]) > max(y1, box[1]))
        ):
            raise ValueError("Control must be equal area, in bounds, and nonoverlapping")
        for name in ("predicted_region", "control_region"):
            response = check.get("responses", {}).get(name, {})
            if response.get("image_id") != image_id or not isinstance(response.get("text"), str):
                raise ValueError("Invalid intervention response")
            retained = matching_prediction(response["text"], b["code"], box)
            field = f"retained_after_{name}_mask"
            if type(check.get(field)) is not bool or check[field] != retained:
                raise ValueError("Stored retention differs from saved response")
            result[field] = retained
        result["control_box"] = control
        clean.append(result)
    return {
        "image_id": image_id,
        "checks": clean,
        "status": "saved_intervention_response",
        "checked_boxes": len(clean),
        "predicted_boxes": len(boxes),
        "note": "저장된 비교 응답입니다. 검출의 정답 여부나 인과적 근거를 입증하지 않습니다.",
    }
