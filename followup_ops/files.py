"""Atomic files and Windows checkpoint snapshots."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import os
from pathlib import Path
import uuid


def guard(root):
    if any((Path(root) / ".git" / x).exists() for x in ("CTO_GATE_OPEN", "MERGE_HEAD")):
        raise RuntimeError("Repository write gate is active")


def read_json(path, default=None):
    if not Path(path).exists():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value, root):
    guard(root)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    guard(root)
    os.replace(temp, path)


@contextlib.contextmanager
def file_lock(path, root):
    guard(root)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if not stream.read(1):
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def shared_read(path):
    """Allow the Windows trainer to atomically replace an open checkpoint."""
    if os.name != "nt":
        with Path(path).open("rb") as stream:
            yield stream
        return
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    handle = create(str(Path(path).resolve()), 0x80000000, 1 | 2 | 4, None, 3, 0x08000000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(fd, "rb") as stream:
        yield stream


def copy_stable(source, destination, root):
    """Copy through an NTFS hard link so training can replace its checkpoint.

    FILE_SHARE_DELETE alone does not let MoveFileEx replace the open target on
    this Windows host. A separate hard-link name was verified to permit it.
    Training checkpoints themselves are immutable once atomically published.
    """
    guard(root)
    source, destination = Path(source), Path(destination)
    staging = Path(root) / "_workspace/recovery_staging"
    staging.mkdir(parents=True, exist_ok=True)
    link = staging / (uuid.uuid4().hex + ".link")
    os.link(source, link)
    before = link.stat()
    destination.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    try:
        with shared_read(link) as src, destination.open("xb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
                h.update(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        after = link.stat()
    finally:
        guard(root)
        link.unlink()
    stable = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    return {
        "sha256": h.hexdigest(),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "stable": stable,
    }
