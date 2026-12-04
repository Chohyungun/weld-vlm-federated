"""Operational failure cases; CPU fixtures only, no live training processes."""

import hashlib
import json
import contextlib
import os
import uuid

import pytest

from followup_ops import recovery as r
from followup_ops import files as checkpoint_files


@pytest.fixture(autouse=True)
def abundant_test_resources(monkeypatch):
    monkeypatch.setattr(
        r,
        "resources",
        lambda *a: {
            "ram_available": 12 * r.GIB,
            "ram_total": 32 * r.GIB,
            "commit_available": 30 * r.GIB,
            "run_disk_free": 40 * r.GIB,
            "backup_disk_free": 10 * r.GIB,
        },
    )


def fixture(tmp_path):
    root = tmp_path / "repo"
    run = root / "outputs/followup_u/test"
    run.mkdir(parents=True)
    p = {
        "source_hashes": {},
        "train_ids": {"C1": ["a", "b"]},
        "config": {"local_epochs": 1, "rounds": 10},
    }
    raw = json.dumps(p, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    p["sha256"] = hashlib.sha256(raw).hexdigest()
    (run / "protocol.json").write_text(json.dumps(p), encoding="utf-8")
    cfg = {
        "root": str(root),
        "run": str(run),
        "backup": str(tmp_path / "backup"),
        "protocol_sha": p["sha256"],
        "config_path": str(tmp_path / "config.json"),
    }
    return r.Supervisor(cfg)


def test_live_orphan_worker_is_not_missed(tmp_path):
    s = fixture(tmp_path)
    cmd = [
        "python.exe",
        str(s.root / "scripts/followup_federated.py"),
        "worker",
        "--run",
        str(s.run),
        "--client",
        "C1",
    ]
    found = r.matching_processes(s.root, s.run, [{"pid": 9, "cmdline": cmd, "create_time": 123}])
    assert found == [{"pid": 9, "created": 123, "role": "worker"}]


def test_unreadable_python_process_blocks_restart(tmp_path):
    s = fixture(tmp_path)
    with pytest.raises(RuntimeError, match="command unavailable"):
        r.matching_processes(s.root, s.run, [{"pid": 9, "name": "python.exe", "cmdline": None}])


def test_different_run_does_not_block(tmp_path):
    s = fixture(tmp_path)
    cmd = ["python", "scripts/followup_federated.py", "run", "--run", "outputs/followup_u/other"]
    assert r.matching_processes(s.root, s.run, [{"pid": 9, "cmdline": cmd}]) == []


def test_hardlink_shared_read_does_not_block_atomic_replace(tmp_path):
    src, new, link = tmp_path / "file", tmp_path / "new", tmp_path / "link"
    src.write_bytes(b"old")
    new.write_bytes(b"new")
    os.link(src, link)
    with r.shared_read(link) as stream:
        new.replace(src)
        assert stream.read() == b"old"
    assert src.read_bytes() == b"new"


def test_copy_remains_coherent_during_live_replacement(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    src, replacement = s.run / "live.pt", s.run / "new.pt"
    src.write_bytes(b"old")
    replacement.write_bytes(b"new")
    original = r.shared_read

    @contextlib.contextmanager
    def concurrent(link):
        with original(link) as stream:
            replacement.replace(src)
            yield stream

    monkeypatch.setattr(checkpoint_files, "shared_read", concurrent)
    dst = s.backup / "copy.pt"
    result = r.copy_stable(src, dst, s.root)
    assert result["stable"] and dst.read_bytes() == b"old"
    assert src.read_bytes() == b"new"


def test_stable_copy_digest(tmp_path):
    s = fixture(tmp_path)
    src = tmp_path / "src"
    src.write_bytes(b"test" * 10000)
    dst = s.backup / "object"
    data = r.copy_stable(src, dst, s.root)
    assert data["stable"] and data["sha256"] == r.digest(dst) == r.digest(src)


def test_manual_stop_never_removed(tmp_path):
    s = fixture(tmp_path)
    (s.run / "STOP").write_text("user pause")
    s.stop_for_pressure("memory")
    assert not s.release_owned_stop()
    assert (s.run / "STOP").read_text() == "user pause"


def test_ownership_change_protects_stop(tmp_path):
    s = fixture(tmp_path)
    s.stop_for_pressure("memory")
    (s.run / "STOP").write_text("manually changed")
    assert not s.release_owned_stop()


def test_own_stop_survives_supervisor_restart(tmp_path):
    s = fixture(tmp_path)
    s.stop_for_pressure("memory")
    restarted = r.Supervisor(s.config)
    assert restarted.release_owned_stop()
    assert not (s.run / "STOP").exists()


def test_resource_hysteresis():
    healthy = {
        "ram_available": 7 * r.GIB,
        "commit_available": 9 * r.GIB,
        "run_disk_free": 9 * r.GIB,
    }
    assert r.recovery_ready(healthy)
    low = {**healthy, "ram_available": r.GIB}
    assert r.pressure_reason(low) and not r.recovery_ready(low)
    intermediate = {**healthy, "ram_available": 3 * r.GIB}
    assert not r.pressure_reason(intermediate) and not r.recovery_ready(intermediate)
    assert r.immediate_pressure({**healthy, "commit_available": 100 * 1024**2})
    assert not r.immediate_pressure(healthy)


def test_missing_primary_with_progress_does_not_restart_from_zero(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    (s.run / "round_01").mkdir()
    (s.run / "round_01/C1.json").write_text('{"cursor": 400}')
    with pytest.raises(ValueError, match="No valid backup"):
        s.repair()


def test_bad_new_backup_falls_back_to_previous(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    (s.backup / "objects").mkdir()
    bad, good = s.backup / "objects/bad.pt", s.backup / "objects/good.pt"
    bad.write_bytes(b"corrupted")
    good.write_bytes(b"good")
    s.index["files"]["round_01/C1.pt"] = [
        {"object": "bad.pt", "sha256": "not-the-hash"},
        {"object": "good.pt", "sha256": r.digest(good)},
    ]
    monkeypatch.setattr(s, "validate", lambda *a: {"cursor": 400})
    assert s.repair() == ["round_01/C1.pt"]
    assert (s.run / "round_01/C1.pt").read_bytes() == b"good"
    assert r.read_json(s.run / "round_01/C1.json")["cursor"] == 400


@pytest.mark.parametrize("old", [None, "{broken", '{"cursor":0}'])
def test_valid_checkpoint_repairs_absent_corrupt_stale_sidecar(tmp_path, monkeypatch, old):
    s = fixture(tmp_path)
    p = s.run / "round_01/C1.pt"
    p.parent.mkdir()
    p.write_bytes(b"checkpoint")
    if old is not None:
        p.with_suffix(".json").write_text(old)
    monkeypatch.setattr(s, "validate", lambda *a: {"cursor": 400, "status": "complete"})
    assert s.repair() == ["round_01/C1.json"]
    assert r.read_json(p.with_suffix(".json")) == {"cursor": 400, "status": "complete"}


def test_no_spawn_when_worker_survives(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    monkeypatch.setattr(r, "matching_processes", lambda *a: [{"pid": 9, "role": "worker"}])
    monkeypatch.setattr(r.subprocess, "Popen", lambda *a, **k: pytest.fail("duplicate launch"))
    s.launch()


def test_restart_budget_persists(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    monkeypatch.setattr(r, "matching_processes", lambda *a: [])
    monkeypatch.setattr(s, "repair", lambda: [])
    s.state["retries"][s.progress_key()] = 2
    s.save()
    s = r.Supervisor(s.config)
    monkeypatch.setattr(s, "repair", lambda: [])
    monkeypatch.setattr(r.subprocess, "Popen", lambda *a, **k: pytest.fail("restart storm"))
    s.launch()
    assert s.state["status"] == "attention_required"


def test_gate_prevents_stop_and_backup_writes(tmp_path):
    s = fixture(tmp_path)
    (s.root / ".git").mkdir()
    (s.root / ".git/CTO_GATE_OPEN").touch()
    with pytest.raises(RuntimeError, match="write gate"):
        s.stop_for_pressure("memory")
    assert not (s.run / "STOP").exists()


def test_source_mismatch_blocks_supervisor(tmp_path):
    s = fixture(tmp_path)
    p = r.read_json(s.run / "protocol.json")
    p["config"]["local_epochs"] = 2
    (s.run / "protocol.json").write_text(json.dumps(p))
    with pytest.raises(ValueError, match="Protocol digest"):
        r.Supervisor(s.config)


def test_new_primary_progress_gets_fresh_retry_budget(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    s.state["retries"][s.progress_key()] = 2  # index has not caught up
    monkeypatch.setattr(r, "matching_processes", lambda *a: [])

    def repaired():
        s.primary_metadata = {"round_01/C1.pt": {"cursor": 800, "steps": 100, "adapter_sha": "new"}}
        return []

    monkeypatch.setattr(s, "repair", repaired)

    class FakeProcess:
        pid = os.getpid()

    monkeypatch.setattr(r.subprocess, "Popen", lambda *a, **k: FakeProcess())
    s.launch()
    assert s.state["status"] == "running"
    assert s.state["retries"][s.progress_key()] == 1


def test_old_launcher_does_not_overwrite_manually_started_job(tmp_path):
    s = fixture(tmp_path)
    s.state.update(owns_launcher=True, controller_pid=1, controller_created=123)
    current = {"status": "running", "controller_pid": 2}
    r.atomic_json(s.run / "JOB_STATUS.json", current, s.root)
    s.update_owned_job([{"pid": 2, "created": 456, "role": "controller"}])
    assert r.read_json(s.run / "JOB_STATUS.json") == current
    assert not s.state["owns_launcher"]


def test_complete_marker_never_starts_validation_under_memory_pressure(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    r.atomic_json(
        s.run / "progress.json", {"status": "complete", "final_test_complete": True}, s.root
    )
    monkeypatch.setattr(r, "matching_processes", lambda *a: [])
    monkeypatch.setattr(
        r,
        "resources",
        lambda *a: {
            "ram_available": r.GIB,
            "commit_available": 2 * r.GIB,
            "run_disk_free": 20 * r.GIB,
            "backup_disk_free": 10 * r.GIB,
        },
    )
    monkeypatch.setattr(r.subprocess, "run", lambda *a, **k: pytest.fail("unsafe verification"))
    assert s.tick()
    assert s.state["status"] == "waiting_for_resources"


def test_actual_cpu_child_restart_is_bounded_and_logs_preserved(tmp_path):
    s = fixture(tmp_path)
    script = s.root / "scripts/followup_federated.py"
    script.parent.mkdir()
    script.write_text(
        'import time\nprint("CPU fault fixture", flush=True)\ntime.sleep(0.5)\nraise SystemExit(42)\n'
    )
    for _ in range(2):
        s.launch()
        assert s.child.wait(timeout=10) == 42
    assert len(list((s.backup / "logs").glob("*.stdout.log"))) == 2
    assert all(
        "CPU fault fixture" in f.read_text() for f in (s.backup / "logs").glob("*.stdout.log")
    )
    s.launch()
    assert s.state["status"] == "attention_required"
    assert len(list((s.backup / "logs").glob("*.stdout.log"))) == 2


@pytest.mark.parametrize(
    "fault",
    ["incomplete_complete", "wrong_steps", "wrong_tokens", "order", "rows", "nan_optimizer"],
)
def test_bad_candidate_is_rejected_before_backup_retention(tmp_path, fault):
    import torch
    from fl.followup import adapter_digest, digest_json, rng_state, shuffled_order

    p = {
        "sha256": "protocol",
        "train_ids": {"C1": ["a", "b", "c", "d"]},
        "config": {"seed": 7, "grad_accum": 2, "local_epochs": 1, "expected_tokens": {"C1": 20}},
    }
    adapter = {"a": torch.tensor([1.0])}
    v = {
        "identity": {
            "protocol_sha": "protocol",
            "round": 0,
            "client": "C1",
            "order_sha": digest_json(
                shuffled_order(4, seed=7, round_index=0, client="C1", epochs=1)
            ),
            "rows_sha": "rows",
        },
        "status": "complete",
        "cursor": 4,
        "steps": 2,
        "supervised_tokens": 20,
        "adapter": adapter,
        "adapter_sha": adapter_digest(adapter),
    }
    if fault == "incomplete_complete":
        v["cursor"] = 2
    elif fault == "wrong_steps":
        v["steps"] = 1
    elif fault == "wrong_tokens":
        v["supervised_tokens"] = 19
    elif fault == "order":
        v["identity"]["order_sha"] = "wrong"
    elif fault == "rows":
        v["identity"]["rows_sha"] = "wrong"
    else:
        v.update(
            status="training",
            cursor=2,
            steps=1,
            rng=rng_state(),
            optimizer={
                "param_groups": [{}],
                "state": {
                    0: {
                        "step": torch.tensor(1),
                        "exp_avg": torch.tensor(float("nan")),
                        "exp_avg_sq": torch.tensor(0.0),
                    }
                },
            },
        )
    path = tmp_path / "candidate.pt"
    torch.save(v, path)
    with pytest.raises(ValueError):
        r.inspect_checkpoint(
            path,
            p,
            "round_01/C1.pt",
            expectations={"protocol_sha": "protocol", "rows_sha": {"C1": "rows"}},
        )


def control_request(s, action, pause_id=None):
    v = {
        "schema": "followup-control-request/v1",
        "request_id": uuid.uuid4().hex,
        "action": action,
        "owner": "manual-user",
        "protocol_sha": s.protocol["sha256"],
        "run": str(s.run),
        "created_at_utc": r.now(),
    }
    if pause_id is not None:
        v["expected_pause_request_id"] = pause_id
    v["sha256"] = hashlib.sha256(
        json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    r.atomic_json(s.backup / "control/requests" / f"{v['request_id']}.json", v, s.root)
    return v


def test_manual_pause_survives_reboot_and_never_auto_releases(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    v = control_request(s, "pause")
    s.accept_controls()
    assert (s.run / "STOP").exists()
    s = r.Supervisor(s.config)
    monkeypatch.setattr(r, "matching_processes", lambda *a: [])
    monkeypatch.setattr(s, "launch", lambda: pytest.fail("manual hold auto-released"))
    s.tick()
    receipt = r.read_json(s.backup / "control/receipts" / f"{v['request_id']}.json")
    assert receipt["status"] == "paused_verified" and receipt["shutdown_safe"]
    assert all(receipt["checks"].values())
    assert (s.run / "STOP").exists()


def test_live_worker_prevents_shutdown_safe(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    v = control_request(s, "pause")
    s.accept_controls()
    s.verify_manual_pause([{"pid": 9, "created": 123, "role": "worker"}])
    receipt = r.read_json(s.backup / "control/receipts" / f"{v['request_id']}.json")
    assert not receipt["shutdown_safe"] and receipt["status"] == "pause_requested"


def test_resume_requires_matching_verified_manual_pause(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    pause = control_request(s, "pause")
    s.accept_controls()
    monkeypatch.setattr(r, "matching_processes", lambda *a: [])
    s.verify_manual_pause([])
    wrong = control_request(s, "resume", "wrong")
    s.accept_controls()
    assert (
        r.read_json(s.backup / "control/receipts" / f"{wrong['request_id']}.json")["status"]
        == "rejected"
    )
    assert (s.run / "STOP").exists()
    s.state["retries"][s.progress_key()] = 2
    resume = control_request(s, "resume", pause["request_id"])
    s.accept_controls()
    assert not (s.run / "STOP").exists() and s.state["manual_hold"] is None
    assert s.state["retries"][s.progress_key()] == 0
    receipt = r.read_json(s.backup / "control/receipts" / f"{resume['request_id']}.json")
    assert receipt["status"] == "resume_released" and not receipt["shutdown_safe"]
    assert all(
        receipt["checks"][k]
        for k in [
            "manual_stop_ownership_verified",
            "frozen_verified",
            "checkpoints_verified",
            "backup_latest_verified",
        ]
    )


def test_missing_latest_backup_blocks_shutdown_safe(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    v = control_request(s, "pause")
    s.accept_controls()
    monkeypatch.setattr(r, "matching_processes", lambda *a: [])
    monkeypatch.setattr(s, "repair", lambda: [])
    monkeypatch.setattr(s, "snapshot", lambda: None)
    p = s.run / "round_01/C1.pt"
    p.parent.mkdir()
    p.write_bytes(b"latest")
    s.verify_manual_pause([])
    receipt = r.read_json(s.backup / "control/receipts" / f"{v['request_id']}.json")
    assert receipt["status"] == "blocked" and not receipt["shutdown_safe"]


def test_malformed_request_cannot_block_later_valid_pause(tmp_path):
    s = fixture(tmp_path)
    requests = s.backup / "control/requests"
    requests.mkdir(parents=True)
    (requests / "bad.json").write_text("{broken")
    v = control_request(s, "pause")
    s.accept_controls()
    assert s.state["manual_hold"]["request"]["request_id"] == v["request_id"]
    assert (s.run / "STOP").exists()
    assert len(list((s.backup / "control/rejected").iterdir())) == 1


def test_resume_verification_failure_preserves_hold_and_reports_blocked(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    pause = control_request(s, "pause")
    s.accept_controls()
    monkeypatch.setattr(r, "matching_processes", lambda *a: [])
    s.verify_manual_pause([])
    resume = control_request(s, "resume", pause["request_id"])

    def broken():
        raise ValueError("Backup damaged")

    monkeypatch.setattr(s, "verify_shadow_current", broken)
    s.accept_controls()
    receipt = r.read_json(s.backup / "control/receipts" / f"{resume['request_id']}.json")
    assert receipt["status"] == "blocked" and not receipt["shutdown_safe"]
    assert s.state["manual_hold"] and (s.run / "STOP").exists()
