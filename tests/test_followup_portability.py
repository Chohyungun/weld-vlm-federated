import json
from pathlib import Path

import pytest

from followup_ops import control
from fl.followup import digest_json


def test_control_requires_an_explicit_config(monkeypatch):
    monkeypatch.delenv("WELD_RECOVERY_CONFIG", raising=False)
    assert control.default_config() is None
    with pytest.raises(SystemExit) as error:
        control.main(["--action", "status"])
    assert error.value.code == 2


def test_control_config_environment(monkeypatch, tmp_path):
    path = tmp_path / "config.json"
    monkeypatch.setenv("WELD_RECOVERY_CONFIG", str(path))
    assert control.default_config() == path


def test_config_binds_any_valid_run_and_rejects_a_different_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "ROOT", tmp_path)
    run = tmp_path / "outputs/followup_u/new_run"
    run.mkdir(parents=True)
    protocol = {"source_hashes": {}, "config": {"rounds": 10}}
    protocol["sha256"] = digest_json(protocol)
    (run / "protocol.json").write_text(json.dumps(protocol))
    config = {
        "root": str(tmp_path),
        "run": str(run),
        "backup": str(tmp_path / "backup"),
        "protocol_sha": protocol["sha256"],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert control.load_config(path)["protocol_sha"] == protocol["sha256"]
    config["protocol_sha"] = "b" * 64
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="지문"):
        control.load_config(path)


def test_refactored_training_sources_are_part_of_new_run_identity(monkeypatch):
    from fl.followup_protocol import source_hashes

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    sources = source_hashes()
    assert {
        "fl/followup_protocol.py",
        "vlm/followup_backend.py",
        "vlm/followup_validation.py",
    } <= set(sources)
