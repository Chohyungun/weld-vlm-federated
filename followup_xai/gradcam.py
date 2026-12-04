"""Grad-CAM on Qwen3.5 vision patches for a saved predicted defect-code occurrence.

The scalar objective is the mean teacher-forced log probability of that code's
tokens, conditional on the saved response prefix. It is not box-coordinate
confidence, correctness, calibration, or a causal validation of an explanation.
References: https://arxiv.org/abs/1610.02391 and
https://github.com/jacobgil/pytorch-grad-cam/blob/master/tutorials/vision_transformers.md
"""

import ctypes
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re

import torch

CLASSES = ("100", "2011", "301", "401")


from followup_core import hashing

digest = hashing.json_digest


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Ambiguous duplicate JSON key")
        result[key] = value
    return result


def prediction_target(text, index, width, height):
    """Strictly locate an unambiguous raw defects[index] code, never a gold label."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_keys)
    start = len(text) - len(text.lstrip())
    obj, end = decoder.raw_decode(text, start)
    if not isinstance(obj, dict) or not isinstance(obj.get("defects"), list):
        raise ValueError("A valid JSON defects list is required")
    if index is not None and (type(index) is not int or not 0 <= index < len(obj["defects"])):
        raise ValueError("Invalid raw defect index")
    matches = list(re.finditer(r'"defects"\s*:\s*\[', text[start:end]))
    if len(matches) != 1:
        raise ValueError("Ambiguous defects list location")
    position = start + matches[0].end()
    if index is None:
        if obj["defects"] != []:
            raise ValueError("Empty-list explanation requires a genuinely empty raw prediction")
        value, list_end = decoder.raw_decode(text, position - 1)
        if value != []:
            raise ValueError("Ambiguous empty defects list")
        return {
            "kind": "predicted_empty_defects_list_mean_log_probability",
            "defect_index": None,
            "iso_code": None,
            "bbox_2d": None,
        }, (position - 1, list_end)
    for number in range(index + 1):
        while text[position].isspace() or text[position] == ",":
            position += 1
        item_start = position
        item, position = decoder.raw_decode(text, position)
        if number == index:
            break
    if not isinstance(item, dict) or item != obj["defects"][index]:
        raise ValueError("Target occurrence does not match parsed prediction")
    code, box = item.get("iso_code"), item.get("bbox_2d")
    if code not in CLASSES or not isinstance(box, list) or len(box) != 4:
        raise ValueError("Unsupported defect code or box")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in box):
        raise ValueError("Nonfinite predicted geometry")
    if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError("Predicted box is outside the model input")
    spans = list(re.finditer(r'"iso_code"\s*:\s*"(?P<code>[0-9]+)"', text[item_start:position]))
    if len(spans) != 1 or spans[0].group("code") != code:
        raise ValueError("Ambiguous defect-code token span")
    span = (item_start + spans[0].start("code"), item_start + spans[0].end("code"))
    return {
        "kind": "predicted_iso_code_mean_log_probability",
        "defect_index": index,
        "iso_code": code,
        "bbox_2d": box,
    }, span


def target_token_indices(offsets, span, allow_shared_punctuation=False):
    indices = [i for i, (a, b) in enumerate(offsets) if a < span[1] and b > span[0]]
    if not indices or (
        not allow_shared_punctuation
        and any(offsets[i][0] < span[0] or offsets[i][1] > span[1] for i in indices)
    ):
        raise ValueError("Defect-code boundary crosses a tokenizer token")
    cursor = span[0]
    for i in indices:
        if max(offsets[i][0], span[0]) != cursor:
            raise ValueError("Defect-code token coverage is incomplete")
        cursor = min(offsets[i][1], span[1])
    if cursor != span[1]:
        raise ValueError("Defect-code token coverage is incomplete")
    return indices


def append_response(enc, ids):
    """Append saved response tokens, preserving image tokens and multimodal types."""
    result = dict(enc)
    prefix = result["input_ids"].shape[1]
    tail = torch.tensor([ids], dtype=result["input_ids"].dtype, device=result["input_ids"].device)
    result["input_ids"] = torch.cat((result["input_ids"], tail), dim=1)
    for key, fill in [("attention_mask", 1), ("mm_token_type_ids", 0), ("token_type_ids", 0)]:
        if key in result:
            old = result[key]
            if old.shape != (1, prefix):
                raise ValueError(f"Unexpected {key} shape")
            result[key] = torch.cat((old, torch.full_like(tail, fill, dtype=old.dtype)), dim=1)
    # Qwen recomputes its multimodal positional indices for the longer sequence.
    result.pop("position_ids", None)
    return result, prefix


def patch_gradcam(activation, gradient, grid, merge_size):
    """Gradient channel averages + ReLU, undoing Qwen's block-major patch packing."""
    t, h, w = map(int, grid)
    if t != 1 or min(h, w, merge_size) <= 0 or h % merge_size or w % merge_size:
        raise ValueError("Only one still image with a valid merge grid is supported")
    a, g = activation.detach().float(), gradient.detach().float()
    if a.ndim != 2 or g.shape != a.shape or a.shape[0] != h * w:
        raise ValueError("Activation/gradient does not match the vision grid")
    if not torch.isfinite(a).all() or not torch.isfinite(g).all():
        raise ValueError("Nonfinite Grad-CAM activation/gradient")
    values = (a * g.mean(dim=0, keepdim=True)).sum(dim=-1).relu()
    values = values.reshape(h // merge_size, w // merge_size, merge_size, merge_size)
    values = values.permute(0, 2, 1, 3).reshape(h, w)
    peak = float(values.max())
    status = "generated" if peak > 0 else "no_positive_attribution"
    if peak > 0:
        values = values / peak
    return values.cpu().tolist(), status


def vision_target_layer(model):
    found = [
        (name, module)
        for name, module in model.named_modules()
        if module.__class__.__name__ == "Qwen3_5VisionModel"
    ]
    if len(found) != 1 or not found[0][1].blocks:
        raise ValueError("Expected one supported Qwen3.5 vision encoder")
    name, visual = found[0]
    return (
        f"{name}.blocks.{len(visual.blocks) - 1}.norm1",
        visual.blocks[-1].norm1,
        visual.spatial_merge_size,
    )


@contextmanager
def capture_visual_features(model, layer):
    """Restore model mode and remove the hook on success or failure."""
    captured = []

    def hook(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 2:
            raise ValueError("Unexpected Qwen vision activation shape")
        # Leaf activation: differentiate features without updating the frozen encoder.
        leaf = output.detach().requires_grad_(True)
        captured.append(leaf)
        return leaf

    handle = layer.register_forward_hook(hook)
    was_training = model.training
    try:
        model.eval()
        yield captured
    finally:
        handle.remove()
        model.train(was_training)


def gradient_map(model, enc, objective_positions, objective_ids):
    """Differentiate a saved prediction's defect-code tokens."""
    layer_name, layer, merge = vision_target_layer(model)
    grid = enc["image_grid_thw"]
    if tuple(grid.shape) != (1, 3):
        raise ValueError("One image is required")
    with capture_visual_features(model, layer) as captured:
        with torch.enable_grad():
            positions = torch.tensor(
                objective_positions, dtype=torch.long, device=enc["input_ids"].device
            )
            output = model(**enc, logits_to_keep=positions, use_cache=False, return_dict=True)
            if len(captured) != 1:
                raise ValueError("Target vision layer must execute exactly once")
            target = torch.tensor(objective_ids, dtype=torch.long, device=output.logits.device)
            if output.logits.shape[:2] != (1, len(target)):
                raise ValueError("Unexpected target logits layout")
            objective = output.logits[0].float().log_softmax(-1).gather(1, target[:, None]).mean()
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite explanation objective")
            (gradient,) = torch.autograd.grad(objective, captured[0])
            heatmap, status = patch_gradcam(captured[0], gradient, grid[0].tolist(), merge)
        return {
            "status": status,
            "target_layer": layer_name,
            "patch_grid": grid[0, 1:].tolist(),
            "heatmap": heatmap,
            "heatmap_sha256": digest(heatmap),
            "objective_value": float(objective.detach()),
            "gradient_l1": float(gradient.detach().float().abs().sum()),
        }


def process_alive(pid):
    if type(pid) is not int or pid <= 0:
        raise ValueError("Invalid process identifier")
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint]
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        # Missing process has ERROR_INVALID_PARAMETER; deny on access uncertainty.
        error = kernel.GetLastError()
        if error == 87:
            return False
        raise RuntimeError(f"Cannot verify GPU job process {pid}: {error}")
    try:
        code = ctypes.c_uint()
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise RuntimeError("Cannot verify active job state")
        return code.value == 259
    finally:
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle(handle)


def assert_no_active_training(run_root, alive=process_alive):
    for path in Path(run_root).glob("*/JOB_STATUS.json"):
        job = json.loads(path.read_text(encoding="utf-8"))
        pids = [job.get("controller_pid"), job.get("wrapper_pid")]
        if any(alive(pid) for pid in pids if pid is not None):
            raise RuntimeError(
                f"GPU explanation deferred while training job is active: {path.parent.name}"
            )
