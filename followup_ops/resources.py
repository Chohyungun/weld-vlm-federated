"""Memory and disk thresholds for training and backup work."""

from __future__ import annotations

import ctypes
import os
import shutil

import psutil

GIB = 1024**3


def validation_ready(r):
    return r["ram_available"] >= 3 * GIB and (
        r.get("commit_available") is None or r["commit_available"] >= 4 * GIB
    )


def resources(run, backup):
    vm = psutil.virtual_memory()
    commit_free = None
    if os.name == "nt":

        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (x, ctypes.c_ulonglong)
                for x in (
                    "total_phys",
                    "avail_phys",
                    "total_page",
                    "avail_page",
                    "total_virtual",
                    "avail_virtual",
                    "extended",
                )
            ]

        m = Memory()
        m.length = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            raise ctypes.WinError()
        commit_free = int(m.avail_page)
    return {
        "ram_available": vm.available,
        "ram_total": vm.total,
        "commit_available": commit_free,
        "run_disk_free": shutil.disk_usage(run).free,
        "backup_disk_free": shutil.disk_usage(backup).free,
    }


def pressure_reason(r):
    if r["ram_available"] < 1536 * 1024**2:
        return "RAM available below 1.5 GiB"
    if r.get("commit_available") is not None and r["commit_available"] < 3 * GIB:
        return "System commit headroom below 3 GiB"
    if r["run_disk_free"] < 6 * GIB:
        return "Training disk free below 6 GiB"
    return None


def recovery_ready(r):
    return (
        r["ram_available"] >= 6 * GIB
        and r["run_disk_free"] >= 8 * GIB
        and (r.get("commit_available") is None or r["commit_available"] >= 8 * GIB)
    )


def immediate_pressure(r):
    return (
        r["ram_available"] < 512 * 1024**2
        or r["run_disk_free"] < GIB
        or (r.get("commit_available") is not None and r["commit_available"] < GIB)
    )
