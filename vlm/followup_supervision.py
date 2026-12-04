"""Explicit input metadata and image-normalized, task-weighted SFT supervision."""

import json
import torch


def input_prompt(base, row, enabled=True):
    if not enabled:
        return base
    meta = row.get("input_metadata") or {}
    material = meta.get("material", row.get("material"))
    if material not in ("ST", "AL"):
        raise ValueError("Known material required; do not infer material from labels")
    info = {k: meta.get(k) for k in ("thickness_mm", "px_per_mm", "quality_level", "rule_set")}
    info.update(material=material, width_px=row["width_px"], height_px=row["height_px"])
    return (
        base
        + "\n제공된 검사 정보: "
        + json.dumps(info, ensure_ascii=False, separators=(",", ":"))
        + "\nnull은 정보 없음이다. 실치수나 품질수준을 추정해 합부를 판정하지 마라. "
        "AL에 대응하는 기준이 없으면 조항을 만들지 마라. 기준표는 전문가 검수 전 연구용 자료다."
    )


def task_weighted_loss(logits, targets, json_token_count, *, example_weight=1.0, json_weight=0.75):
    """Each image contributes a bounded weighted mean; return true token accounting."""
    logits = logits.reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    if len(logits) != len(targets) or not 0 < json_token_count < len(targets):
        raise ValueError("Invalid JSON/narrative loss boundary")
    if not 0 < json_weight < 1 or not 0 < example_weight < 100:
        raise ValueError("Invalid supervision weight")
    if (targets < 0).any():
        raise ValueError("Only supervised target tokens belong here")
    ce = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
    loss = (
        json_weight * ce[:json_token_count].mean()
        + (1 - json_weight) * ce[json_token_count:].mean()
    ) * example_weight
    return loss, 1, len(targets)
