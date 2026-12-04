import json

import pytest
import torch

from followup_xai.gradcam import (
    append_response,
    assert_no_active_training,
    gradient_map,
    patch_gradcam,
    prediction_target,
    target_token_indices,
)


def test_target_is_raw_prediction_occurrence_not_other_code_or_narrative():
    text = (
        '{"defects":[{"iso_code":"100","bbox_2d":[1,2,4,5]},'
        '{"iso_code":"2011","bbox_2d":[2,3,5,6]}],"verdict":null}\n100 2011'
    )
    target, span = prediction_target(text, 1, 10, 10)
    assert target["iso_code"] == "2011" and text[slice(*span)] == "2011"
    assert target["defect_index"] == 1 and span[1] < text.index("\n")


@pytest.mark.parametrize(
    "text",
    [
        '{"defects":[],"defects":[{"iso_code":"100","bbox_2d":[1,2,4,5]}]}',
        '{"defects":[{"iso_code":"100","bbox_2d":[1,2,40,5]}]}',
        '{"defects":[{"iso_code":"100","bbox_2d":[1,2,NaN,5]}]}',
        '{"defects":[{"iso_code":"999","bbox_2d":[1,2,4,5]}]}',
    ],
)
def test_ambiguous_or_invalid_prediction_rejected(text):
    with pytest.raises(ValueError):
        prediction_target(text, 0, 10, 10)


def test_code_token_alignment_rejects_boundaries_crossing_punctuation():
    assert target_token_indices([(0, 3), (3, 6), (6, 7), (7, 8)], (3, 7)) == [1, 2]
    with pytest.raises(ValueError):
        target_token_indices([(0, 4), (4, 7)], (3, 7))
    with pytest.raises(ValueError):
        target_token_indices([(3, 4), (5, 7)], (3, 7))


def test_empty_prediction_target_is_not_invalid_nonempty_list():
    text = '{"defects":[],"verdict":null}\nexplanation'
    target, span = prediction_target(text, None, 10, 10)
    assert text[slice(*span)] == "[]" and target["defect_index"] is None
    assert target["kind"] == "predicted_empty_defects_list_mean_log_probability"
    assert target_token_indices([(9, 12), (12, 14)], span, allow_shared_punctuation=True) == [0, 1]
    with pytest.raises(ValueError):
        prediction_target('{"defects":[{"iso_code":"2.4.6","bbox_2d":[1,2,3,4]}]}', None, 10, 10)


def test_append_response_retains_image_types_without_reusing_prompt_positions():
    enc = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3),
        "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
        "position_ids": torch.arange(3)[None],
    }
    out, n = append_response(enc, [4, 5])
    assert n == 3 and out["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert out["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0]]
    assert out["attention_mask"].tolist() == [[1, 1, 1, 1, 1]]
    assert "position_ids" not in out and enc["input_ids"].shape[1] == 3


def test_cam_undoes_qwen_merge_order_and_uses_gradient_not_attention():
    # Packed 2x2 blocks are restored to their actual image positions.
    positions = [
        (y, x) for by in (0, 2) for bx in (0, 2) for y in (by, by + 1) for x in (bx, bx + 1)
    ]
    activation = torch.tensor([[float(y * 4 + x + 1)] for y, x in positions])
    gradient = torch.ones_like(activation)
    cam, status = patch_gradcam(activation, gradient, (1, 4, 4), 2)
    assert status == "generated"
    torch.testing.assert_close(torch.tensor(cam), torch.arange(1, 17).reshape(4, 4).float() / 16)
    blank, status = patch_gradcam(activation, -gradient, (1, 4, 4), 2)
    assert status == "no_positive_attribution" and not torch.tensor(blank).any()


@pytest.mark.parametrize("grid", [(2, 4, 4), (1, 3, 4), (1, 0, 4)])
def test_cam_rejects_video_and_invalid_spatial_layout(grid):
    with pytest.raises(ValueError):
        patch_gradcam(torch.ones(16, 2), torch.ones(16, 2), grid, 2)


def test_active_job_blocks_explanation_even_if_status_label_is_stale(tmp_path):
    folder = tmp_path / "active"
    folder.mkdir()
    (folder / "JOB_STATUS.json").write_text(
        json.dumps({"status": "failed", "controller_pid": 123}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="deferred"):
        assert_no_active_training(tmp_path, alive=lambda pid: pid == 123)
    assert_no_active_training(tmp_path, alive=lambda pid: False)


def test_actual_qwen_architecture_cpu_gradient_and_parameter_preservation():
    # Tiny random model + synthetic patches test the real installed architecture.
    # This is deliberately NOT the trained 4B model or a radiograph explanation.
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(1)
    torch.manual_seed(19)
    cfg = Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "layer_types": ["full_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [1, 1, 2],
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=61,
        video_token_id=63,
        vision_start_token_id=60,
        vision_end_token_id=62,
    )
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    enc = {
        "input_ids": torch.tensor([[60, 61, 61, 61, 61, 62, 5, 6, 7]]),
        "attention_mask": torch.ones(1, 9, dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 0, 0, 0, 0]]),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "pixel_values": torch.randn(16, 24),
    }
    result = gradient_map(model, enc, [6, 7], [6, 7])
    assert result["gradient_l1"] > 0
    assert result["patch_grid"] == [4, 4]
    assert torch.isfinite(torch.tensor(result["heatmap"])).all()
    assert all(torch.equal(before[n], v) and v.grad is None for n, v in model.named_parameters())
    assert not model.training
    assert not model.model.visual.blocks[-1].norm1._forward_hooks
