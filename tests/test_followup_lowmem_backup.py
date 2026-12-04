"""Durable low-memory copies survive validation deferral and restart."""

import json
import zipfile

import pytest

from followup_ops import recovery as r
from tests.test_followup_recovery_guard import fixture


def resources(gib):
    return {
        "ram_available": gib * r.GIB,
        "ram_total": 32 * r.GIB,
        "commit_available": 30 * r.GIB,
        "run_disk_free": 40 * r.GIB,
        "backup_disk_free": 10 * r.GIB,
    }


def checkpoint(path, cursor):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "state.json",
            json.dumps(
                {
                    "cursor": cursor,
                    "steps": cursor // 8,
                    "status": "training",
                    "adapter_sha": str(cursor),
                }
            ),
        )


def inspect(path, rel):
    try:
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read("state.json"))
    except zipfile.BadZipFile as exc:
        raise ValueError("bad ZIP") from exc


def setup(tmp_path, monkeypatch, gib=2):
    s = fixture(tmp_path)
    monkeypatch.setattr(r, "resources", lambda *a: resources(gib))
    monkeypatch.setattr(s, "validate", inspect)
    return s, s.run / "round_01/C1.pt"


def test_byte_copy_is_durable_at_two_gib_without_loading_tensors(tmp_path, monkeypatch):
    s, path = setup(tmp_path, monkeypatch)
    checkpoint(path, 400)
    monkeypatch.setattr(s, "validate", lambda *a: pytest.fail("loaded tensors under low memory"))
    s.snapshot()
    entry = s.index["pending"]["round_01/C1.pt"][0]
    assert r.digest(s.backup / "objects" / entry["object"]) == r.digest(path)
    assert s.index["files"] == {} and s.state["pending_validation_paths"] == 1
    assert not (s.run / "STOP").exists()
    # Reloading after a process crash keeps the candidate and skips duplicate copying.
    fresh = r.Supervisor(s.config)
    monkeypatch.setattr(fresh, "validate", lambda *a: pytest.fail("validation"))
    fresh.snapshot()
    assert fresh.index["pending"] == s.index["pending"]
    assert len(list((s.backup / "objects").glob("*.pt"))) == 1


def test_deferred_validation_keeps_latest_and_previous_verified_copy(tmp_path, monkeypatch):
    s, path = setup(tmp_path, monkeypatch, 4)
    checkpoint(path, 400)
    s.snapshot()
    old = s.index["files"]["round_01/C1.pt"][0]
    checkpoint(path, 800)

    def deferred(*a):
        raise r.ValidationDeferred("memory fell during inspection")

    monkeypatch.setattr(s, "validate", deferred)
    s.snapshot()
    assert s.index["files"]["round_01/C1.pt"][0] == old
    assert s.index["pending"]["round_01/C1.pt"]
    assert (s.backup / "objects" / old["object"]).exists()
    monkeypatch.setattr(s, "validate", inspect)
    s.snapshot()
    assert s.index["pending"] == {}
    assert s.index["files"]["round_01/C1.pt"][0]["metadata"]["cursor"] == 800


def test_corrupt_new_copy_never_replaces_verified_backup(tmp_path, monkeypatch):
    s, path = setup(tmp_path, monkeypatch, 4)
    checkpoint(path, 400)
    s.snapshot()
    old = s.index["files"]["round_01/C1.pt"][0]
    path.write_bytes(b"interrupted write")
    s.snapshot()
    assert s.index["files"]["round_01/C1.pt"][0] == old and not s.index["pending"]
    assert "byte copy failed" in s.state["backup_warning"]


def test_pending_retention_is_bounded_and_does_not_prune_verified(tmp_path, monkeypatch):
    s, path = setup(tmp_path, monkeypatch, 4)
    checkpoint(path, 400)
    s.snapshot()
    old = s.index["files"]["round_01/C1.pt"][0]
    monkeypatch.setattr(r, "resources", lambda *a: resources(2))
    for cursor in (800, 1200, 1600):
        checkpoint(path, cursor)
        s.snapshot()
    assert len(s.index["pending"]["round_01/C1.pt"]) == 2
    assert len(list((s.backup / "objects").glob("*.pt"))) == 3
    assert (s.backup / "objects" / old["object"]).exists()


@pytest.mark.parametrize("primary_state", ["missing", "corrupt", "valid_but_older"])
def test_restart_restores_latest_pending_copy_not_stale_verified(
    tmp_path, monkeypatch, primary_state
):
    s, path = setup(tmp_path, monkeypatch, 4)
    checkpoint(path, 400)
    s.snapshot()
    monkeypatch.setattr(r, "resources", lambda *a: resources(2))
    checkpoint(path, 800)
    s.snapshot()
    if primary_state == "missing":
        path.unlink()
    elif primary_state == "corrupt":
        path.write_bytes(b"corrupt")
    else:
        checkpoint(path, 400)
    fresh = r.Supervisor(s.config)
    monkeypatch.setattr(fresh, "validate", inspect)
    monkeypatch.setattr(r, "resources", lambda *a: resources(8))
    assert fresh.repair() == ["round_01/C1.pt"]
    assert inspect(path, "")["cursor"] == 800
    assert r.read_json(path.with_suffix(".json"))["cursor"] == 800


def test_bad_pending_bytes_fall_back_to_verified_copy(tmp_path, monkeypatch):
    s, path = setup(tmp_path, monkeypatch, 4)
    checkpoint(path, 400)
    s.snapshot()
    monkeypatch.setattr(r, "resources", lambda *a: resources(2))
    checkpoint(path, 800)
    s.snapshot()
    p = s.backup / "objects" / s.index["pending"]["round_01/C1.pt"][0]["object"]
    p.write_bytes(b"bad")
    path.unlink()
    monkeypatch.setattr(r, "resources", lambda *a: resources(8))
    s.repair()
    assert inspect(path, "")["cursor"] == 400


def test_gate_prevents_new_low_memory_copy(tmp_path, monkeypatch):
    s, path = setup(tmp_path, monkeypatch)
    checkpoint(path, 400)
    (s.root / ".git").mkdir()
    (s.root / ".git/MERGE_HEAD").touch()
    with pytest.raises(RuntimeError):
        s.snapshot()
    assert not (s.backup / "objects").exists()


def test_live_training_copies_before_analysis_memory_threshold(tmp_path, monkeypatch):
    s, path = setup(tmp_path, monkeypatch)
    checkpoint(path, 400)
    monkeypatch.setattr(r, "matching_processes", lambda *a: [{"pid": 999, "role": "worker"}])
    monkeypatch.setattr(s, "update_owned_job", lambda *a: None)
    monkeypatch.setattr(s, "refresh_live_charts", lambda: pytest.fail("heavy charts under 6 GiB"))
    s.tick()
    assert s.index["pending"]["round_01/C1.pt"] and s.state["status"] == "observing_training"
    assert not (s.run / "STOP").exists()


def test_memory_drop_terminates_only_the_validation_child(tmp_path, monkeypatch):
    s = fixture(tmp_path)
    readings = iter([resources(4), resources(1)])
    monkeypatch.setattr(r, "resources", lambda *a: next(readings))
    killed = []

    class Owned:
        def children(self, recursive):
            return []

        def is_running(self):
            return True

        def memory_info(self):
            return type("Memory", (), {"rss": 100 * 1024**2})()

        def kill(self):
            killed.append(123456789)

    class Child:
        pid = 123456789

        def communicate(self, timeout):
            if killed:
                return ("", "")
            raise r.subprocess.TimeoutExpired("validator", timeout)

        def poll(self):
            return None

    monkeypatch.setattr(r.subprocess, "Popen", lambda *a, **k: Child())
    monkeypatch.setattr(r.psutil, "Process", lambda pid: Owned())
    monkeypatch.setattr(r.psutil, "wait_procs", lambda *a, **k: ([], []))
    with pytest.raises(r.ValidationDeferred):
        s.validate(s.run / "state.pt", "round_01/C1.pt")
    assert killed == [123456789] and not (s.run / "STOP").exists()
