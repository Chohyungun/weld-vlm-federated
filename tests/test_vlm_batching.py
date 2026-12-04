import pytest
import torch

from vlm.batching import collate_encoded
from vlm.loss_norm import supervised_ce_sum


def example(ids, prompt):
    x = torch.tensor([ids])
    labels = x.clone()
    labels[:, :prompt] = -100
    return (
        {
            "input_ids": x,
            "attention_mask": torch.ones_like(x),
            "mm_token_type_ids": torch.zeros_like(x),
            "pixel_values": torch.ones((4, 3)),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        },
        labels,
        prompt,
    )


def test_padding_keeps_images_and_masks_targets():
    a, b = example([1, 2, 3, 4], 2), example([1, 5, 6, 7, 8, 9], 3)
    enc, labels, keep = collate_encoded([a, b], pad_token_id=0)
    assert enc["attention_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]
    assert labels.tolist() == [[-100, -100, 3, 4, -100, -100], [-100, -100, -100, 7, 8, 9]]
    assert enc["pixel_values"].shape == (8, 3)
    assert enc["image_grid_thw"].shape == (2, 3)
    assert keep == 5


def test_batched_token_loss_and_gradient_match_serial_sum():
    torch.manual_seed(12)
    weight = torch.randn(10, 10, requires_grad=True)
    examples = [example([1, 2, 3, 4], 2), example([1, 5, 6, 7, 8, 9], 3)]
    serial_loss = 0
    serial_tokens = 0
    for enc, labels, prompt in examples:
        loss, count = supervised_ce_sum(weight[enc["input_ids"]][:, :-1], labels[:, 1:])
        serial_loss = serial_loss + loss
        serial_tokens += count
    serial_grad = torch.autograd.grad(serial_loss / serial_tokens, weight)[0]
    enc, labels, keep = collate_encoded(examples, pad_token_id=0)
    logits = weight[enc["input_ids"]][:, -keep:]
    loss, count = supervised_ce_sum(logits[:, :-1], labels[:, -(keep - 1) :])
    batch_grad = torch.autograd.grad(loss / count, weight)[0]
    assert count == serial_tokens == 5
    torch.testing.assert_close(loss, serial_loss)
    torch.testing.assert_close(batch_grad, serial_grad)


def test_unknown_processor_field_is_rejected():
    enc, labels, prompt = example([1, 2, 3], 1)
    enc["position_ids"] = torch.zeros((3, 1, 3), dtype=torch.long)
    with pytest.raises(ValueError, match="Unsupported"):
        collate_encoded([(enc, labels, prompt)], pad_token_id=0)


def test_unmasked_prompt_is_rejected():
    enc, labels, prompt = example([1, 2, 3], 1)
    labels[0, 0] = 1
    with pytest.raises(ValueError, match="unmasked"):
        collate_encoded([(enc, labels, prompt)], pad_token_id=0)
