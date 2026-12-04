"""Right-pad image/text training examples without supervising padding tokens.

The legacy single-example training path is unchanged. This collator supports
the tensors emitted by the registered Qwen image processor; unknown fields
fail explicitly so video or position tensors cannot be silently misbatched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch


def collate_encoded(
    examples: Sequence[tuple[Mapping[str, torch.Tensor], torch.Tensor, int]],
    *,
    pad_token_id: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
    """Return encoded batch, masked labels, and shared supervised logit suffix."""
    if not examples:
        raise ValueError("At least one encoded example is required")
    keys = set(examples[0][0])
    sequence_keys = {"input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"}
    image_keys = {"pixel_values", "image_grid_thw"}
    if not {"input_ids", "attention_mask", *image_keys}.issubset(keys):
        raise ValueError("Missing required image/text processor fields")
    if keys - sequence_keys - image_keys:
        raise ValueError(
            f"Unsupported processor fields: {sorted(keys - sequence_keys - image_keys)}"
        )
    max_length = max(labels.shape[-1] for _, labels, _ in examples)
    min_prompt = min(prompt for _, _, prompt in examples)
    fields: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    all_labels = []
    for encoded, labels, prompt in examples:
        if set(encoded) != keys:
            raise ValueError("Processor fields differ between examples")
        if labels.ndim != 2 or labels.shape[0] != 1 or labels.shape != encoded["input_ids"].shape:
            raise ValueError("Expected matching single-example input_ids and labels")
        length = labels.shape[1]
        if not 1 <= prompt < length or (labels[:, :prompt] != -100).any():
            raise ValueError("Invalid or unmasked generation prefix")
        if encoded["image_grid_thw"].shape != (1, 3):
            raise ValueError("Exactly one image per example is required")
        for key in keys:
            value = encoded[key]
            if key in sequence_keys:
                if value.shape != labels.shape:
                    raise ValueError(f"Unexpected sequence shape for {key}")
                fill = pad_token_id if key == "input_ids" else 0
                value = torch.nn.functional.pad(value, (0, max_length - length), value=fill)
            fields[key].append(value)
        all_labels.append(torch.nn.functional.pad(labels, (0, max_length - length), value=-100))
    return (
        {k: torch.cat(v, dim=0) for k, v in fields.items()},
        torch.cat(all_labels, dim=0),
        max_length - min_prompt + 1,
    )
