"""Control-request contract tests. Only temporary synthetic files are written."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import pytest

from followup_ops import control


@pytest.fixture
def cfg(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    return {
        "root": str(root),
        "run": str(root / "outputs/followup_u/synthetic"),
        "backup": str(tmp_path / "backup"),
        "protocol_sha": "a" * 64,
        "config_path": str(tmp_path / "config.json"),
    }


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def state_for(cfg, request, receipt=None):
    return {
        "schema": "followup-control-state/v1",
        "protocol_sha": cfg["protocol_sha"],
        "run": cfg["run"],
        "manual_pause_request_id": request["request_id"],
        "status": "paused_verified",
        "shutdown_safe": True,
        "latest_receipt": receipt if receipt is not None else receipt_for(cfg, request),
    }


def receipt_for(cfg, request, status="paused_verified"):
    return {
        "schema": "followup-control-receipt/v1",
        "request_id": request["request_id"],
        "request_sha256": request["sha256"],
        "action": request["action"],
        "protocol_sha": cfg["protocol_sha"],
        "run": cfg["run"],
        "status": status,
        "shutdown_safe": request["action"] == "pause",
        "checks": {k: True for k in (*control.PAUSE_CHECKS, *control.RESUME_CHECKS)},
    }


def test_publish_is_complete_exclusive_and_does_not_touch_stop(cfg, monkeypatch):
    request = control.make_request(cfg, "pause")
    real_link = os.link
    seen = []

    def checked_link(source, target):
        body = json.loads(Path(source).read_text(encoding="utf-8"))
        control.validate_request(body, cfg, filename=target)
        seen.append(body)
        return real_link(source, target)

    monkeypatch.setattr(control.os, "link", checked_link)
    path = control.publish_request(cfg, request)
    assert seen == [request]
    assert json.loads(path.read_text()) == request
    assert not list(path.parent.glob("*.tmp"))
    assert not Path(cfg["run"]).exists()
    with pytest.raises(FileExistsError):
        control.publish_request(cfg, request)
    assert json.loads(path.read_text()) == request


@pytest.mark.parametrize("marker", ["CTO_GATE_OPEN", "MERGE_HEAD"])
def test_gate_prevents_request_publication(cfg, marker):
    gate = Path(cfg["root"]) / ".git" / marker
    gate.parent.mkdir()
    gate.touch()
    with pytest.raises(RuntimeError):
        control.publish_request(cfg, control.make_request(cfg, "pause"))
    assert not control.control_root(cfg).exists()


@pytest.mark.parametrize("mutation", ["hash", "id", "filename", "protocol", "run"])
def test_rejects_request_tampering_or_wrong_target(cfg, mutation):
    request = control.make_request(cfg, "pause")
    filename = request["request_id"] + ".json"
    if mutation == "hash":
        request["action"] = "resume"
    elif mutation == "filename":
        filename = "b" * 32 + ".json"
    else:
        key = {"id": "request_id", "protocol": "protocol_sha", "run": "run"}[mutation]
        request[key] = "../wrong" if mutation in ("id", "run") else "b" * 64
        request["sha256"] = control.canonical_digest(request)
    with pytest.raises(ValueError):
        control.validate_request(request, cfg, filename=filename)


def test_resume_requires_current_manual_pause_identity(cfg):
    with pytest.raises(ValueError):
        control.make_request(cfg, "resume", state={})
    pause = control.make_request(cfg, "pause")
    resume = control.make_request(cfg, "resume", state=state_for(cfg, pause))
    assert resume["expected_pause_request_id"] == pause["request_id"]


@pytest.mark.parametrize("field", ["request_id", "request_sha256", "action", "protocol_sha", "run"])
def test_receipt_from_another_request_is_rejected(cfg, field):
    request = control.make_request(cfg, "pause")
    receipt = receipt_for(cfg, request)
    receipt[field] = "wrong"
    with pytest.raises(ValueError):
        control.validate_receipt(receipt, request, cfg)


@pytest.mark.parametrize("missing_check", control.PAUSE_CHECKS)
def test_shutdown_requires_every_safety_check(cfg, missing_check):
    request = control.make_request(cfg, "pause")
    receipt = receipt_for(cfg, request)
    assert control.verified_pause(receipt, request, cfg, state_for(cfg, request), [])
    receipt["checks"][missing_check] = False
    assert not control.verified_pause(receipt, request, cfg, state_for(cfg, request, receipt), [])


def test_live_worker_or_new_hold_blocks_old_shutdown_receipt(cfg):
    request = control.make_request(cfg, "pause")
    receipt = receipt_for(cfg, request)
    state = state_for(cfg, request)
    assert not control.verified_pause(
        receipt, request, cfg, state, [{"pid": 123, "role": "worker"}]
    )
    state["manual_pause_request_id"] = "b" * 32
    assert not control.verified_pause(receipt, request, cfg, state, [])


@pytest.mark.parametrize(
    "fault", ["blocked_state", "unsafe_state", "different_latest", "missing_latest"]
)
def test_conflicting_current_state_rejects_old_safe_receipt(cfg, fault):
    request = control.make_request(cfg, "pause")
    receipt = receipt_for(cfg, request)
    state = state_for(cfg, request, deepcopy(receipt))
    assert control.verified_pause(receipt, request, cfg, state, [])
    if fault == "blocked_state":
        state["status"] = "blocked"
    elif fault == "unsafe_state":
        state["shutdown_safe"] = False
    elif fault == "different_latest":
        state["latest_receipt"]["message"] = "newer blocked verification"
    else:
        del state["latest_receipt"]
    assert not control.verified_pause(receipt, request, cfg, state, [])


def test_queued_resume_blocks_old_shutdown_confirmation(cfg):
    pause = control.make_request(cfg, "pause")
    resume = control.make_request(cfg, "resume", state=state_for(cfg, pause))
    control.publish_request(cfg, pause)
    control.publish_request(cfg, resume)
    assert control.pending_resume(cfg, pause["request_id"])
    reply = receipt_for(cfg, resume, "rejected")
    put(control.control_root(cfg) / "receipts" / (resume["request_id"] + ".json"), reply)
    assert not control.pending_resume(cfg, pause["request_id"])


def test_timeout_preserves_request_and_never_creates_stop(cfg):
    request = control.make_request(cfg, "pause")
    path = control.publish_request(cfg, request)
    time = [0]
    result, receipt = control.wait_for_receipt(
        cfg,
        request,
        4,
        clock=lambda: time[0],
        sleep=lambda value: time.__setitem__(0, time[0] + value),
        running_processes=lambda *args: [{"pid": 123}],
    )
    assert result == "pending" and receipt is None
    assert path.exists() and time[0] == 4
    assert not Path(cfg["run"]).exists()


def test_pause_wait_returns_only_verified_current_receipt(cfg):
    request = control.make_request(cfg, "pause")
    control.publish_request(cfg, request)
    put(control.control_root(cfg) / "state.json", state_for(cfg, request))
    put(
        control.control_root(cfg) / "receipts" / (request["request_id"] + ".json"),
        receipt_for(cfg, request),
    )
    status, _ = control.wait_for_receipt(cfg, request, 0, running_processes=lambda *a: [])
    assert status == "paused_verified"


def test_resume_receipt_requires_owner_frozen_checkpoint_backup_checks(cfg):
    pause = control.make_request(cfg, "pause")
    request = control.make_request(cfg, "resume", state=state_for(cfg, pause))
    path = control.control_root(cfg) / "receipts" / (request["request_id"] + ".json")
    receipt = receipt_for(cfg, request, "resume_released")
    for field in control.RESUME_CHECKS:
        invalid = deepcopy(receipt)
        invalid["checks"][field] = False
        put(path, invalid)
        assert control.wait_for_receipt(cfg, request, 0)[0] == "pending"
    put(path, receipt)
    assert control.wait_for_receipt(cfg, request, 0)[0] == "resume_released"


def test_guardian_inventory_finds_redirector_and_actual_python(cfg):
    command = [
        "python.exe",
        "scripts/guard_followup_training.py",
        "watch",
        "--config",
        cfg["config_path"],
    ]
    entries = [
        {"pid": 1, "create_time": 10, "cmdline": command},
        {"pid": 2, "create_time": 11, "cmdline": command},
        {
            "pid": 3,
            "cmdline": [
                "python.exe",
                "scripts/guard_followup_training.py",
                "inspect",
                "--config",
                cfg["config_path"],
            ],
        },
    ]
    assert control.guardian_processes(cfg, entries) == [
        {"pid": 1, "created": 10},
        {"pid": 2, "created": 11},
    ]


def test_existing_guardian_is_not_started_again(cfg):
    def forbidden(*args, **kwargs):
        raise AssertionError("must not launch")

    assert (
        control.start_registered_guardian(cfg, inventory=lambda c: [{"pid": 1}], launcher=forbidden)
        == "already_running"
    )


def test_startup_changed_or_disabled_does_not_launch(cfg, tmp_path):
    calls = []
    startup = tmp_path / "startup.vbs"
    startup.write_text("synthetic startup only")
    cfg.update(startup_file=str(startup), startup_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="지문"):
        control.start_registered_guardian(
            cfg, inventory=lambda c: [], launcher=lambda *a, **k: calls.append(a)
        )
    cfg["startup_sha256"] = hashlib.sha256(startup.read_bytes()).hexdigest()
    disabled = Path(cfg["backup"]) / "DISABLE"
    disabled.parent.mkdir()
    disabled.touch()
    with pytest.raises(RuntimeError, match="사용 중지"):
        control.start_registered_guardian(
            cfg, inventory=lambda c: [], launcher=lambda *a, **k: calls.append(a)
        )
    assert not calls


@pytest.mark.skipif(os.name != "nt", reason="Registered Windows startup")
def test_verified_startup_uses_only_registered_script_without_actual_spawn(cfg, tmp_path):
    startup = tmp_path / "startup.vbs"
    startup.write_text("synthetic startup only")
    cfg.update(
        startup_file=str(startup), startup_sha256=hashlib.sha256(startup.read_bytes()).hexdigest()
    )
    calls = []
    result = control.start_registered_guardian(
        cfg, inventory=lambda c: [], launcher=lambda *a, **k: calls.append((a, k))
    )
    assert result == "startup_requested"
    assert calls[0][0][0][-1] == str(startup)
    assert Path(calls[0][0][0][0]).name.lower() == "wscript.exe"


def test_main_timeout_does_not_claim_safe_shutdown(cfg, monkeypatch, capsys):
    monkeypatch.setattr(control, "load_config", lambda path: cfg)
    monkeypatch.setattr(control, "start_registered_guardian", lambda c: "already_running")
    assert (
        control.main(["--config", cfg["config_path"], "--action", "pause", "--wait-seconds", "0"])
        == 2
    )
    output = capsys.readouterr().out
    assert "컴퓨터를 종료해도 됩니다" not in output
    assert "안전한 종료는 아직 확인되지 않았습니다" in output
    assert not Path(cfg["run"]).exists()


def test_status_does_not_write_or_launch(cfg, monkeypatch, capsys):
    monkeypatch.setattr(control, "matching_processes", lambda *a: [{"pid": 1}])
    monkeypatch.setattr(control, "guardian_processes", lambda c: [{"pid": 2}])
    assert control.show_status(cfg) == 0
    assert not Path(cfg["backup"]).exists()
    assert "실행 중" in capsys.readouterr().out


def test_resume_release_message_is_not_running_confirmation(cfg, monkeypatch, capsys):
    pause = control.make_request(cfg, "pause")
    put(control.control_root(cfg) / "state.json", state_for(cfg, pause))
    monkeypatch.setattr(control, "load_config", lambda path: cfg)
    monkeypatch.setattr(control, "start_registered_guardian", lambda c: "already_running")
    monkeypatch.setattr(control, "wait_for_receipt", lambda *a: ("resume_released", {}))
    assert (
        control.main(["--config", cfg["config_path"], "--action", "resume", "--wait-seconds", "0"])
        == 0
    )
    text = capsys.readouterr().out
    assert "자원 상태를 확인한 뒤 재개합니다" in text
    assert "학습 재개를 확인했습니다" not in text


def integrated_supervisor(tmp_path, monkeypatch):
    """Real Supervisor and tiny CPU checkpoint; all paths are inside tmp_path."""
    from followup_ops import recovery
    import torch
    from fl.followup import adapter_digest

    torch.set_num_threads(1)
    root = tmp_path / "integrated_repo"
    run = root / "outputs/followup_u/synthetic"
    run.mkdir(parents=True)
    protocol = {
        "source_hashes": {},
        "train_ids": {"C1": ["a", "b"]},
        "config": {"local_epochs": 1, "rounds": 10},
    }
    protocol["sha256"] = control.canonical_digest(protocol)
    put(run / "protocol.json", protocol)
    config = {
        "root": str(root),
        "run": str(run),
        "backup": str(tmp_path / "integrated_backup"),
        "protocol_sha": protocol["sha256"],
        "config_path": str(tmp_path / "fixture_config.json"),
    }
    monkeypatch.setattr(
        recovery,
        "resources",
        lambda *a: {
            "ram_available": 12 * recovery.GIB,
            "ram_total": 32 * recovery.GIB,
            "commit_available": 30 * recovery.GIB,
            "run_disk_free": 40 * recovery.GIB,
            "backup_disk_free": 10 * recovery.GIB,
        },
    )
    monkeypatch.setattr(recovery, "matching_processes", lambda *a: [])
    monkeypatch.setattr(
        recovery.Supervisor,
        "validate",
        lambda self, path, relative: recovery.inspect_checkpoint(path, self.protocol, relative),
    )
    monkeypatch.setattr(
        recovery.Supervisor,
        "launch",
        lambda self: pytest.fail("Unexpected process launch in manual-control fixture"),
    )
    adapter = {"synthetic": torch.tensor([1.0])}
    (run / "global").mkdir()
    torch.save(
        {
            "protocol_sha": protocol["sha256"],
            "round": 0,
            "adapter": adapter,
            "adapter_sha": adapter_digest(adapter),
        },
        run / "global/round_00.pt",
    )
    return recovery.Supervisor(config), recovery


def test_integration_pause_reload_resume_uses_actual_guardian_and_cli_contract(
    tmp_path, monkeypatch
):
    supervisor, recovery = integrated_supervisor(tmp_path, monkeypatch)
    cfg = supervisor.config
    # Existing resource STOP belongs to the guardian; manual hold must take precedence.
    supervisor.stop_for_pressure("synthetic resource pressure")
    pause = control.make_request(cfg, "pause")
    control.publish_request(cfg, pause)
    assert supervisor.tick()
    assert (
        control.wait_for_receipt(cfg, pause, 0, running_processes=lambda *a: [])[0]
        == "paused_verified"
    )
    assert (supervisor.run / "STOP").exists()
    assert supervisor.index["files"]["global/round_00.pt"]
    restarted = recovery.Supervisor(cfg)
    for _ in range(3):
        assert restarted.tick()
    state = control.read_json(control.control_root(cfg) / "state.json")
    assert state["manual_pause_request_id"] == pause["request_id"]
    assert (restarted.run / "STOP").exists()
    resume = control.make_request(cfg, "resume", state=state)
    control.publish_request(cfg, resume)
    assert control.pending_resume(cfg, pause["request_id"])
    restarted.accept_controls()
    assert (
        control.wait_for_receipt(cfg, resume, 0, running_processes=lambda *a: [])[0]
        == "resume_released"
    )
    assert restarted.state["manual_hold"] is None
    assert not (restarted.run / "STOP").exists()


def test_integration_reloaded_hold_cannot_reuse_safe_receipt_with_corrupt_backup(
    tmp_path, monkeypatch
):
    supervisor, recovery = integrated_supervisor(tmp_path, monkeypatch)
    cfg = supervisor.config
    pause = control.make_request(cfg, "pause")
    control.publish_request(cfg, pause)
    supervisor.tick()
    assert (
        control.wait_for_receipt(cfg, pause, 0, running_processes=lambda *a: [])[0]
        == "paused_verified"
    )
    backup = (
        supervisor.backup / "objects" / supervisor.index["files"]["global/round_00.pt"][0]["object"]
    )
    backup.write_bytes(b"corrupt synthetic backup")
    restarted = recovery.Supervisor(cfg)
    restarted.tick()
    receipt = control.read_json(
        control.control_root(cfg) / "receipts" / (pause["request_id"] + ".json")
    )
    assert receipt["status"] == "blocked"
    assert receipt["shutdown_safe"] is False
    assert (restarted.run / "STOP").exists()


def test_click_launchers_have_windows_line_endings_and_fixed_powershell_targets():
    folder = Path(control.ROOT) / "scripts/windows"
    for action in ("일시중지", "재개", "상태확인"):
        raw = (folder / f"학습_{action}.cmd").read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
        text = raw.decode("utf-8")
        assert (
            f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0학습_{action}.ps1" %*'
            in text
        )
        assert "chcp 65001 >nul" in text
        assert (folder / f"학습_{action}.ps1").is_file()
