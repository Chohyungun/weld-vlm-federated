"""Validate an actual-gradient report before the local UI displays its heatmap."""

import hashlib
import json
import math
import re


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def empty_prediction_span(text):
    """Require the raw first JSON list to be empty, not merely filtered boxes."""

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON key")
            obj[key] = value
        return obj

    try:
        first = len(text) - len(text.lstrip())
        decoder = json.JSONDecoder(object_pairs_hook=unique)
        obj, end = decoder.raw_decode(text, first)
        if not isinstance(obj, dict) or obj.get("defects") != []:
            return None
        matches = list(re.finditer(r'"defects"\s*:\s*\[', text[first:end]))
        if len(matches) != 1:
            return None
        start = first + matches[0].end() - 1
        value, end = decoder.raw_decode(text, start)
        return (start, end) if value == [] else None
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None


def is_empty_prediction(text):
    return empty_prediction_span(text) is not None


def objective_metadata(record, text, expected_span=None):
    span = record.get("objective_character_span")
    offsets = record.get("objective_token_offsets")
    if (
        not isinstance(span, list)
        or len(span) != 2
        or any(type(v) is not int for v in span)
        or not 0 <= span[0] < span[1] <= len(text)
        or (expected_span is not None and tuple(span) != expected_span)
        or not isinstance(offsets, list)
        or not offsets
    ):
        raise ValueError("Invalid explanation objective span")
    cursor = span[0]
    shared = False
    for offset in offsets:
        if (
            not isinstance(offset, list)
            or len(offset) != 2
            or any(type(v) is not int for v in offset)
            or not 0 <= offset[0] < offset[1] <= len(text)
            or not offset[0] < span[1]
            or not offset[1] > span[0]
            or max(offset[0], span[0]) != cursor
        ):
            raise ValueError("Invalid explanation token offsets")
        cursor = min(offset[1], span[1])
        shared |= offset[0] < span[0] or offset[1] > span[1]
    if (
        cursor != span[1]
        or type(record.get("shared_boundary_punctuation")) is not bool
        or record["shared_boundary_punctuation"] != shared
        or record.get("objective_token_text") != text[offsets[0][0] : offsets[-1][1]]
    ):
        raise ValueError("Explanation tokens differ from saved response")
    return {
        k: record[k]
        for k in (
            "objective_character_span",
            "objective_token_offsets",
            "objective_token_text",
            "shared_boundary_punctuation",
        )
    }


def bound_maps(report, *, binding, image_id, input_sha, generation, boxes, row_sha=None):
    if (
        report.get("schema") != "followup-gradcam/v1"
        or report.get("method") != "gradcam"
        or report.get("actual_model_gradients") is not True
        or report.get("expert_reviewed") is not False
    ):
        raise ValueError("Not an actual-gradient Grad-CAM report")
    if digest({k: v for k, v in report.items() if k != "report_sha256"}) != report.get(
        "report_sha256"
    ):
        raise ValueError("Grad-CAM report checksum mismatch")
    if report.get("binding") != binding:
        raise ValueError("Grad-CAM model or evaluation binding mismatch")
    records = report.get("records")
    if not isinstance(records, list):
        raise ValueError("Invalid Grad-CAM record list")
    result = []
    seen = set()
    for record in records:
        if record.get("image_id") != image_id:
            continue
        text_sha = hashlib.sha256(generation["text"].encode()).hexdigest()
        if (
            record.get("input_sha256") != input_sha
            or record.get("prediction_text_sha256") != text_sha
        ):
            raise ValueError("Grad-CAM input or prediction mismatch")
        if "row_sha256" in record and record["row_sha256"] != row_sha:
            raise ValueError("Grad-CAM source row mismatch")
        target = record.get("target", {})
        objective = {}
        if target.get("kind") == "predicted_empty_defects_list_mean_log_probability":
            if (
                not all(
                    k in target and target[k] is None
                    for k in ("defect_index", "iso_code", "bbox_2d")
                )
                or not is_empty_prediction(generation["text"])
                or boxes
            ):
                raise ValueError("Empty-list target requires a raw empty defects list")
            key = ("empty_defects", None)
            box_id = None
            objective = objective_metadata(
                record, generation["text"], empty_prediction_span(generation["text"])
            )
        elif target.get("kind") == "predicted_iso_code_mean_log_probability":
            index = target.get("defect_index")
            if type(index) is not int:
                raise ValueError("Invalid Grad-CAM target index")
            box = next(
                (
                    b
                    for b in boxes
                    if b["defect_index"] == index
                    and b["code"] == target.get("iso_code")
                    and b["bbox"] == target.get("bbox_2d")
                ),
                None,
            )
            if box is None:
                raise ValueError("Grad-CAM target differs from displayed box")
            key = ("defect", index)
            box_id = box["id"]
        else:
            raise ValueError("Unsupported Grad-CAM target")
        if key in seen:
            raise ValueError("Duplicate Grad-CAM target")
        seen.add(key)
        grid = record.get("patch_grid")
        heatmap = record.get("heatmap")
        if (
            not isinstance(grid, list)
            or len(grid) != 2
            or any(type(v) is not int or v <= 0 for v in grid)
            or grid[0] * grid[1] > 65536
            or not isinstance(heatmap, list)
            or len(heatmap) != grid[0]
            or any(not isinstance(row, list) or len(row) != grid[1] for row in heatmap)
        ):
            raise ValueError("Invalid Grad-CAM grid")
        values = [v for row in heatmap for v in row]
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values
        ):
            raise ValueError("Invalid normalized attribution")
        if digest(heatmap) != record.get("heatmap_sha256"):
            raise ValueError("Grad-CAM heatmap checksum mismatch")
        status = record.get("status")
        if status not in ("generated", "no_positive_attribution") or (status == "generated") != any(
            v > 0 for v in values
        ):
            raise ValueError("Grad-CAM status disagrees with heatmap")
        layer = record.get("target_layer")
        if not isinstance(layer, str) or not layer:
            raise ValueError("Grad-CAM layer missing")
        result.append(
            {
                "image_id": image_id,
                "box_id": box_id,
                "target": {k: target[k] for k in ("kind", "defect_index", "iso_code", "bbox_2d")},
                "status": status,
                "target_layer": layer,
                "patch_grid": grid,
                "heatmap": heatmap,
                "report_sha256": report["report_sha256"],
                **objective,
            }
        )
    return result
