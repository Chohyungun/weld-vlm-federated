import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from followup_core.hashing import file_digest, json_digest
from followup_xai.gradcam import capture_visual_features


def test_shared_hashes_keep_unicode_key_order_and_streamed_file_bytes(tmp_path):
    value = {"b": [1, 2.5, None], "a": "용접"}
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert json_digest(value) == hashlib.sha256(canonical.encode()).hexdigest()
    path = tmp_path / "payload"
    raw = b"x" * (1024 * 1024 + 17)
    path.write_bytes(raw)
    assert file_digest(path) == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_visual_capture_releases_hook_and_restores_mode(training, fail):
    layer = torch.nn.Linear(2, 2)
    model = torch.nn.Sequential(layer).train(training)
    original = {name: value.detach().clone() for name, value in model.named_parameters()}
    try:
        with capture_visual_features(model, layer) as features:
            result = model(torch.ones(1, 2))
            assert not model.training and features == [result]
            assert result.is_leaf and result.requires_grad
            if fail:
                raise ValueError("injected explanation failure")
    except ValueError:
        assert fail
    assert model.training is training
    assert not layer._forward_hooks
    assert all(
        torch.equal(original[name], value) and value.grad is None
        for name, value in model.named_parameters()
    )


def test_release_checks_reject_corruption_with_python_optimization(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "READY.json").write_text(json.dumps({"pairs_sha256": "0" * 64}))
    (tmp_path / "pairs.jsonl").write_text("{}\n")
    command = [
        sys.executable,
        "-B",
        "-O",
        "scripts/verify_followup_data_release.py",
        "--dataset",
        str(tmp_path),
        "--masked-cases",
        str(tmp_path / "masked.json"),
        "--conflict-cases",
        str(tmp_path / "conflict.json"),
    ]
    result = subprocess.run(
        command,
        cwd=root,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "ValueError: pairs.jsonl" in result.stderr
    assert not (tmp_path / "RELEASE_CHECK.json").exists()
