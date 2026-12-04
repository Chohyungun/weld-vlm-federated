import pytest
import torch
from vlm.followup_supervision import input_prompt, task_weighted_loss


def test_input_prompt_never_contains_gold_boxes_or_defect_labels():
    r = {
        "material": "AL",
        "width_px": 1280,
        "height_px": 720,
        "skeleton": {"defects": [{"secret": "do-not-copy"}]},
    }
    p = input_prompt("inspect", r)
    assert "do-not-copy" not in p and '"material":"AL"' in p and "null" in p


def test_loss_is_image_and_task_normalized_not_description_length_weighted():
    logits = torch.tensor([[1.0, 2.0], [3.0, 1.0], [2.0, 4.0]], requires_grad=True)
    y = torch.tensor([0, 1, 1])
    loss, mass, tokens = task_weighted_loss(logits, y, 2, example_weight=2.0)
    more = torch.cat([logits[:2], logits[2:].repeat(10, 1)])
    long, _, n = task_weighted_loss(
        more, torch.cat([y[:2], y[2:].repeat(10)]), 2, example_weight=2.0
    )
    assert mass == 1 and tokens == 3 and n == 12
    assert long.detach().item() == pytest.approx(loss.detach().item())
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_invalid_segmentation_fails_instead_of_silently_reweighting():
    with pytest.raises(ValueError):
        task_weighted_loss(torch.zeros(3, 2), torch.zeros(3, dtype=torch.long), 3)
