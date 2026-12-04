"""Independent CPU fault injections against frozen production checkpoint routines."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import pytest
import psutil

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "tests/helpers"
SPEC = importlib.util.spec_from_file_location(
    "recovery_fault_worker", AUDIT / "recovery_fault_worker.py"
)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)
torch = worker.torch
followup = worker.followup


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    (tmp_path / ".synthetic-recovery-test").write_text("synthetic-only")
    monkeypatch.setenv("WELD_FAULT_TEST_ROOT", str(tmp_path.resolve()))
    followup.guard(ROOT)
    return tmp_path


def child(mode, folder):
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(AUDIT / "recovery_fault_worker.py"),
            mode,
            str(folder),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        creationflags=flags,
    )


def assert_same_result(result, reference):
    assert result["adapter_sha"] == reference["adapter_sha"]
    assert result["cursor"] == reference["cursor"] == 26
    assert result["steps"] == reference["steps"] == 10
    assert result["supervised_tokens"] == reference["supervised_tokens"] == 182
    assert result["loss_normalization_mass"] == reference["loss_normalization_mass"] == 26
    assert result["loss_sum"] == reference["loss_sum"]


@pytest.mark.parametrize(
    ("mode", "returncode"),
    [("kill_after_update", 87), ("kill_during_write", 88), ("oom_loss", 1), ("oom_optimizer", 1)],
)
def test_abrupt_process_exit_or_oom_replays_only_uncommitted_updates(sandbox, mode, returncode):
    reference = worker.train(sandbox / "reference")
    failed = child(mode, sandbox / "interrupted")
    assert failed.returncode == returncode, failed.stderr
    if mode.startswith("oom"):
        assert "OutOfMemoryError" in failed.stderr
    saved = followup.read_checkpoint(sandbox / "interrupted/C1.pt")
    assert saved["status"] == "training"
    assert saved["cursor"] == 9 and saved["steps"] == 3
    assert {"adapter", "optimizer", "rng", "cursor", "steps"} <= set(saved)
    assert saved["rng"]["cuda"] is None
    if mode == "kill_during_write":
        assert (sandbox / "interrupted/C1.pt.tmp").read_bytes() == b"interrupted checkpoint bytes"
    backend = worker.SyntheticBackend()
    resumed = worker.train(sandbox / "interrupted", backend)
    assert len(backend.seen) == 17
    assert_same_result(resumed, reference)
    # Completed-client fast path does not repeat work.
    backend = worker.SyntheticBackend()
    assert_same_result(worker.train(sandbox / "interrupted", backend), reference)
    assert backend.seen == []


def pause_at_checkpoint(folder):
    def pause(step):
        if step == 3:
            raise RuntimeError("synthetic pause after committed checkpoint")

    with pytest.raises(RuntimeError, match="synthetic pause"):
        worker.train(folder, after_update=pause)


def test_checkpoint_committed_before_sidecar_failure_can_resume(sandbox, monkeypatch):
    reference = worker.train(sandbox / "reference")
    real_save = followup.save_json

    def fail_sidecar(path, value, **kwargs):
        if Path(path).parent == sandbox / "interrupted":
            raise OSError("synthetic sidecar failure after .pt commit")
        return real_save(path, value, **kwargs)

    monkeypatch.setattr(followup, "save_json", fail_sidecar)
    with pytest.raises(OSError, match="sidecar failure"):
        worker.train(sandbox / "interrupted")
    saved = followup.read_checkpoint(sandbox / "interrupted/C1.pt")
    assert saved["steps"] == 3
    monkeypatch.setattr(followup, "save_json", real_save)
    assert_same_result(worker.train(sandbox / "interrupted"), reference)


def test_stale_sidecar_and_partial_temp_cannot_advance_resume_cursor(sandbox):
    reference = worker.train(sandbox / "reference")
    pause_at_checkpoint(sandbox / "interrupted")
    followup.guard(ROOT)
    (sandbox / "interrupted/C1.json").write_text(
        json.dumps({"status": "complete", "cursor": 99999}), encoding="utf-8"
    )
    followup.guard(ROOT)
    (sandbox / "interrupted/C1.pt.tmp").write_bytes(b"partial future state")
    assert_same_result(worker.train(sandbox / "interrupted"), reference)


def test_disk_write_failure_preserves_previous_atomic_checkpoint(sandbox):
    path = sandbox / "checkpoint.pt"
    followup.save_checkpoint(path, {"epoch": 3, "value": torch.tensor([1.0])}, repo=ROOT)
    before = followup.file_sha(path)

    def disk_full(stream):
        stream.write(b"partial replacement")
        raise OSError(28, "synthetic no space left")

    with pytest.raises(OSError, match="no space left"):
        followup.atomic_write(path, disk_full, repo=ROOT)
    assert followup.file_sha(path) == before
    assert followup.read_checkpoint(path)["epoch"] == 3


def test_replace_failure_preserves_previous_checkpoint(sandbox, monkeypatch):
    path = sandbox / "checkpoint.pt"
    followup.save_checkpoint(path, {"epoch": 3}, repo=ROOT)
    before = followup.file_sha(path)

    def denied(*args):
        raise PermissionError("synthetic sharing violation")

    monkeypatch.setattr(followup.os, "replace", denied)
    with pytest.raises(PermissionError, match="sharing violation"):
        followup.save_checkpoint(path, {"epoch": 6}, repo=ROOT)
    assert followup.file_sha(path) == before


def test_existing_lock_file_is_harmless_after_owner_process_killed(sandbox):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    process = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(AUDIT / "recovery_fault_worker.py"),
            "lock",
            str(sandbox),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        creationflags=flags,
    )
    output = queue.Queue()
    reader = threading.Thread(target=lambda: output.put(process.stdout.readline()), daemon=True)
    reader.start()
    owner = None
    try:
        ready = json.loads(output.get(timeout=30))
        assert ready["locked"] is True
        owner = psutil.Process(ready["pid"])
        owner_created = owner.create_time()
        owner_args = owner.cmdline()
        assert str(AUDIT / "recovery_fault_worker.py") in owner_args and str(sandbox) in owner_args
        with pytest.raises(OSError):
            with followup.run_lock(sandbox, repo=ROOT):
                pass
        process.kill()  # Only this test-created redirector or actual owner.
        process.wait(timeout=10)
        redirector_left_owner_alive = False
        if ready["pid"] != process.pid:
            # Windows venv launcher death is not Python worker death.
            assert owner.is_running() and owner.create_time() == owner_created
            redirector_left_owner_alive = True
            with pytest.raises(OSError):
                with followup.run_lock(sandbox, repo=ROOT):
                    pass
            owner.kill()  # Bound by this test's ready message, cmdline and create time.
            owner.wait(timeout=10)
        assert (sandbox / "run.lock").exists()
        # TerminateProcess can signal before all file-lock cleanup is observable.
        # Retry only after the known test owner has exited, never delete run.lock.
        deadline = time.monotonic() + 5
        attempts = 0
        while True:
            attempts += 1
            try:
                with followup.run_lock(sandbox, repo=ROOT):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        followup.guard(ROOT)
        (sandbox / "lock_cleanup.json").write_text(
            json.dumps(
                {
                    "attempts_after_owner_exit": attempts,
                    "redirector_pid_differed_from_python_pid": ready["pid"] != process.pid,
                    "redirector_termination_left_owner_alive": redirector_left_owner_alive,
                }
            ),
            encoding="utf-8",
        )
    finally:
        if owner is not None and owner.is_running():
            if owner.create_time() == owner_created:
                owner.kill()
                owner.wait(timeout=10)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        process.stdout.close()
        process.stderr.close()


def test_corrupt_primary_does_not_automatically_fall_back_to_backup(sandbox):
    reference = worker.train(sandbox / "reference")
    folder = sandbox / "interrupted"
    pause_at_checkpoint(folder)
    path = folder / "C1.pt"
    previous = path.read_bytes()
    digest = followup.file_sha(path)
    followup.guard(ROOT)
    (folder / "C1.verified_backup.pt").write_bytes(previous)
    followup.guard(ROOT)
    path.write_bytes(previous[:32])
    with pytest.raises((RuntimeError, EOFError, OSError, ValueError)):
        worker.train(folder)
    # Test-only explicit restoration demonstrates why an external verified backup is needed.
    assert followup.file_sha(folder / "C1.verified_backup.pt") == digest
    followup.guard(ROOT)
    path.write_bytes(previous)
    assert_same_result(worker.train(folder), reference)


def test_missing_primary_restarts_client_despite_existing_progress_sidecar(sandbox):
    pause_at_checkpoint(sandbox / "interrupted")
    followup.guard(ROOT)
    (sandbox / "interrupted/C1.pt").unlink()
    backend = worker.SyntheticBackend()
    result = worker.train(sandbox / "interrupted", backend)
    assert result["cursor"] == 26
    assert len(backend.seen) == 26  # No implicit restoration from JSON progress.


def test_optimizer_payload_has_no_independent_integrity_digest(sandbox):
    reference = worker.train(sandbox / "reference")
    folder = sandbox / "interrupted"
    pause_at_checkpoint(folder)
    saved = followup.read_checkpoint(folder / "C1.pt")
    altered = copy.deepcopy(saved)
    for state in altered["optimizer"]["state"].values():
        state["exp_avg"].add_(0.25)
    assert altered["adapter_sha"] == saved["adapter_sha"]
    followup.save_checkpoint(folder / "C1.pt", altered, repo=ROOT)
    resumed = worker.train(folder)
    assert resumed["adapter_sha"] != reference["adapter_sha"]
    # This test records the integrity gap, not approval to alter training state.


@pytest.mark.parametrize("field", ["optimizer", "rng"])
def test_partial_training_checkpoint_missing_required_state_fails_closed(sandbox, field):
    folder = sandbox / "interrupted"
    pause_at_checkpoint(folder)
    saved = followup.read_checkpoint(folder / "C1.pt")
    del saved[field]
    followup.save_checkpoint(folder / "C1.pt", saved, repo=ROOT)
    with pytest.raises(KeyError, match=field):
        worker.train(folder)
