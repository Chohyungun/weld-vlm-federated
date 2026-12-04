"""Monitor training, retain checkpoints, and resume interrupted local runs.

The supervisor leaves training parameters unchanged and acquires the run lock
only after all training processes have exited.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import psutil

from followup_ops.files import (
    guard as guard,
    read_json as read_json,
    digest as digest,
    atomic_json as atomic_json,
    file_lock as file_lock,
    shared_read as shared_read,
    copy_stable as copy_stable,
)
from followup_ops.resources import (
    resources as resources,
    pressure_reason as pressure_reason,
    recovery_ready as recovery_ready,
    immediate_pressure as immediate_pressure,
    validation_ready as validation_ready,
)
from followup_ops.checkpoints import (
    ValidationDeferred as ValidationDeferred,
    transport_check as transport_check,
    inspect_checkpoint as inspect_checkpoint,
)

GIB = 1024**3


def now():
    return datetime.now(timezone.utc).isoformat()


def matching_processes(root, run, processes=None):
    """A surviving worker prevents relaunch even when its parent has died."""
    if processes is None:
        processes = psutil.process_iter(["pid", "create_time", "cmdline", "name"])
    found = []
    root, run = Path(root).resolve(), Path(run).resolve()
    for proc in processes:
        try:
            info = proc if isinstance(proc, dict) else proc.info
            cmd = info.get("cmdline") or []
            if not cmd and "python" in (info.get("name") or "").lower():
                raise RuntimeError("Python process command unavailable; no automatic relaunch")
            if not any(Path(s).name.lower() == "followup_federated.py" for s in cmd):
                continue
            if "--run" not in cmd:
                continue
            i = cmd.index("--run")
            if i + 1 >= len(cmd):
                continue
            value = Path(cmd[i + 1])
            value = value if value.is_absolute() else root / value
            if value.resolve() == run:
                found.append(
                    {
                        "pid": info["pid"],
                        "created": info.get("create_time"),
                        "role": "worker" if "worker" in cmd else "controller",
                    }
                )
        except psutil.NoSuchProcess:
            continue
        except (OSError, psutil.Error):
            # Inability to read a relevant process must not silently allow a restart.
            raise RuntimeError("Process inventory unavailable; no automatic relaunch")
    return found


def freeze_check(root, run):
    p = read_json(Path(run) / "protocol.json")
    canonical = json.dumps(
        {k: v for k, v in p.items() if k != "sha256"},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != p["sha256"]:
        raise ValueError("Protocol digest mismatch")
    for rel, expected in p["source_hashes"].items():
        if digest(Path(root) / rel) != expected:
            raise ValueError(f"Frozen source changed: {rel}")
    return p


class Supervisor:
    def __init__(self, config):
        self.config = config
        self.root, self.run, self.backup = [
            Path(config[k]).resolve() for k in ("root", "run", "backup")
        ]
        if not self.run.is_relative_to(self.root / "outputs/followup_u"):
            raise ValueError("Unexpected run location")
        self.backup.mkdir(parents=True, exist_ok=True)
        self.state_path = self.backup / "supervisor.json"
        self.state = read_json(
            self.state_path,
            {
                "schema": "followup-recovery/v1",
                "retries": {},
                "events": [],
                "pressure_polls": 0,
                "healthy_polls": 0,
            },
        )
        self.index = read_json(self.backup / "index.json", {"files": {}})
        self.index.setdefault("pending", {})
        self.protocol = freeze_check(self.root, self.run)
        if self.protocol["sha256"] != config["protocol_sha"]:
            raise ValueError("Unexpected protocol")
        self.child = None
        self.primary_metadata = None
        self._round_review_signature = None
        self._live_charts_signature = None

    def save(self, **values):
        self.state.update(values, checked_at=now(), supervisor_pid=os.getpid())
        atomic_json(self.state_path, self.state, self.root)

    def event(self, kind, **values):
        self.state["events"] = (self.state["events"] + [{"at": now(), "event": kind, **values}])[
            -100:
        ]

    def validate(self, path, relative):
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(self.root / "scripts/guard_followup_training.py"),
            "inspect",
            "--config",
            self.config["config_path"],
            "--checkpoint",
            str(path),
            "--relative",
            relative,
        ]
        if not validation_ready(resources(self.run, self.backup)):
            raise ValidationDeferred("Tensor validation awaits 3 GiB RAM and 4 GiB commit headroom")
        process = subprocess.Popen(
            cmd,
            cwd=self.root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + 180
        peak = 0
        try:
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    live = resources(self.run, self.backup)
                    try:
                        owner = psutil.Process(process.pid)
                        owned = [owner, *owner.children(recursive=True)]
                        rss = sum(p.memory_info().rss for p in owned if p.is_running())
                    except psutil.NoSuchProcess:
                        rss = 0
                    peak = max(peak, rss)
                    if (
                        live["ram_available"] < 1536 * 1024**2
                        or rss > 1536 * 1024**2
                        or (
                            live.get("commit_available") is not None
                            and live["commit_available"] < 3 * GIB
                        )
                        or time.monotonic() > deadline
                    ):
                        raise ValidationDeferred(
                            "Tensor validation paused to preserve training memory/time budget"
                        )
            if process.returncode:
                raise ValueError("Checkpoint validation failed: " + stderr[-1500:])
            self.state["last_validation_peak_rss_bytes"] = peak
            return json.loads(stdout)
        finally:
            if process.poll() is None:
                # Only the child created above and its venv redirector descendants.
                owner = psutil.Process(process.pid)
                owned = [*owner.children(recursive=True), owner]
                for p in owned:
                    with contextlib.suppress(psutil.NoSuchProcess):
                        p.kill()
                psutil.wait_procs(owned, timeout=5)
                process.communicate(timeout=5)

    def validate_pending(self):
        """Promote durable copies only after full tensor/optimizer/RNG checks."""
        warning = None
        for rel in sorted(list(self.index["pending"])):
            for entry in list(self.index["pending"].get(rel, [])):
                if not validation_ready(resources(self.run, self.backup)):
                    return "Latest byte copies retained; tensor validation awaiting memory"
                path = self.backup / "objects" / entry["object"]
                try:
                    transport_check(path, entry)
                    meta = self.validate(path, rel)
                except ValidationDeferred as exc:
                    return str(exc)
                except (ValueError, OSError) as exc:
                    warning = f"Backup candidate rejected: {rel}: {exc}"
                    self.event(
                        "backup_candidate_rejected",
                        relative=rel,
                        object=entry["object"],
                        error=str(exc),
                    )
                    self.index["pending"][rel].remove(entry)
                    atomic_json(self.backup / "index.json", self.index, self.root)
                    guard(self.root)
                    path.unlink(missing_ok=True)
                    continue
                old = self.index["files"].get(rel, [])
                promoted = {
                    **entry,
                    "metadata": meta,
                    "validation": "tensor_optimizer_rng_verified",
                    "validated_at": now(),
                }
                keep = 1 if meta.get("status") == "complete" or rel.startswith("global/") else 2
                candidates = [promoted, *old]
                candidates.sort(
                    key=lambda v: (v["metadata"].get("cursor", 0), v["mtime_ns"]), reverse=True
                )
                self.index["files"][rel] = candidates[:keep]
                self.index["pending"][rel].remove(entry)
                atomic_json(self.backup / "index.json", self.index, self.root)
                for obsolete in candidates[keep:]:
                    guard(self.root)
                    (self.backup / "objects" / obsolete["object"]).unlink(missing_ok=True)
                self.event(
                    "checkpoint_backed_up",
                    relative=rel,
                    cursor=meta.get("cursor"),
                    steps=meta.get("steps"),
                    sha256=entry["sha256"],
                )
            if not self.index["pending"].get(rel):
                self.index["pending"].pop(rel, None)
                atomic_json(self.backup / "index.json", self.index, self.root)
        return warning

    def snapshot(self):
        """Persist low-memory byte copies first; tensor checks can be deferred."""
        warning = None
        for src in sorted(
            list((self.run / "global").glob("*.pt")) + list(self.run.glob("round_*/*.pt"))
        ):
            rel = src.relative_to(self.run).as_posix()
            old = self.index["files"].get(rel, [])
            pending = self.index["pending"].get(rel, [])
            stat = src.stat()
            if any(
                (v["mtime_ns"], v["size"]) == (stat.st_mtime_ns, stat.st_size)
                for v in [*pending, *old]
            ):
                continue
            fresh = resources(self.run, self.backup)
            if immediate_pressure(fresh):
                self.stop_for_pressure(pressure_reason(fresh))
                warning = "Byte-copy deferred for critical resource pressure"
                break
            if shutil.disk_usage(self.backup).free - stat.st_size < 3 * GIB:
                warning = "Backup disk reserve: shadow copy deferred; trainer unchanged"
                continue
            name = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}.pt"
            dst = self.backup / "objects" / name
            try:
                result = copy_stable(src, dst, self.root)
                if not result["stable"]:
                    raise ValueError("Checkpoint changed while copying")
                transport_check(dst, result)
            except Exception as exc:
                guard(self.root)
                dst.unlink(missing_ok=True)
                warning = f"Checkpoint byte copy failed: {rel}: {exc}"
                continue
            result.update(
                object=name, captured_at=now(), validation="sha256_readback_and_zip_crc_only"
            )
            # Keep two pending generations without removing the last fully verified one.
            self.index["pending"][rel] = [result, *pending][:2]
            atomic_json(self.backup / "index.json", self.index, self.root)
            for entry in pending[1:]:
                obsolete = self.backup / "objects" / entry["object"]
                guard(self.root)
                obsolete.unlink(missing_ok=True)
            self.event("checkpoint_bytes_durable", relative=rel, sha256=result["sha256"])
        validation_warning = self.validate_pending()
        self.save(
            backup_warning=warning or validation_warning,
            backed_up_paths=len(self.index["files"]),
            pending_validation_paths=sum(bool(v) for v in self.index["pending"].values()),
        )

    def stop_for_pressure(self, reason):
        stop = self.run / "STOP"
        if stop.exists():
            return
        token = {
            "owner": "followup-recovery",
            "token": uuid.uuid4().hex,
            "reason": reason,
            "at": now(),
        }
        # Persist ownership first: a crash cannot turn an unrelated STOP into ours.
        self.save(owned_stop=token)
        guard(self.root)
        try:
            with stop.open("x", encoding="utf-8") as f:
                json.dump(token, f)
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            self.save(owned_stop=None)
            return
        self.event("resource_pause_requested", reason=reason)

    def release_owned_stop(self):
        stop = self.run / "STOP"
        owned = self.state.get("owned_stop")
        if not owned or not stop.exists():
            return False
        try:
            actual = read_json(stop)
        except (ValueError, OSError):
            return False
        if actual != owned:
            return False
        guard(self.root)
        stop.unlink()
        self.save(owned_stop=None)
        return True

    def repair(self):
        """Caller holds run.lock and has excluded live workers/controllers."""
        repaired = []
        self.primary_metadata = {}
        relatives = set(self.index["files"]) | set(self.index["pending"])
        for base in [self.run / "global", *self.run.glob("round_*")]:
            for path in list(base.glob("*.pt")) + list(base.glob("*.json")):
                relatives.add(path.with_suffix(".pt").relative_to(self.run).as_posix())
        for rel in sorted(relatives):
            if not recovery_ready(resources(self.run, self.backup)):
                raise RuntimeError("Checkpoint repair postponed for current resource pressure")
            versions = self.index["files"].get(rel, [])
            pending = self.index["pending"].get(rel, [])
            path = self.run / rel
            primary = None
            if path.exists():
                try:
                    metadata = self.validate(path, rel)
                    stat = path.stat()
                    known = next(
                        (
                            v
                            for v in versions
                            if (v["size"], v["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns)
                        ),
                        None,
                    )
                    if known and digest(path) != known["sha256"]:
                        raise ValueError("Primary differs from captured whole-file digest")
                    primary = (path, metadata)
                except ValueError:
                    pass
            candidate = primary
            # A valid but older primary can survive an interrupted replacement.
            for entry in [*pending, *versions]:
                if (
                    primary
                    and entry.get("metadata", {}).get("cursor", -1) <= primary[1].get("cursor", 0)
                    and entry in versions
                ):
                    continue
                src = self.backup / "objects" / entry["object"]
                if src.exists() and digest(src) == entry["sha256"]:
                    try:
                        meta = self.validate(src, rel)
                        if candidate is None or meta.get("cursor", 0) > candidate[1].get(
                            "cursor", 0
                        ):
                            candidate = (src, meta)
                    except ValueError:
                        continue
            if candidate is None:
                raise ValueError(f"No valid backup for {rel}")
            src, meta = candidate
            if src == path:
                try:
                    current_meta = read_json(path.with_suffix(".json"))
                except (ValueError, OSError):
                    current_meta = None
                if current_meta != meta:
                    atomic_json(path.with_suffix(".json"), meta, self.root)
                    repaired.append(path.with_suffix(".json").relative_to(self.run).as_posix())
                self.primary_metadata[rel] = meta
                continue
            temp = path.with_name(path.name + ".recovery.tmp")
            guard(self.root)
            path.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as inp, temp.open("wb") as out:
                shutil.copyfileobj(inp, out, 1024 * 1024)
                out.flush()
                os.fsync(out.fileno())
            guard(self.root)
            if path.exists():
                path.rename(path.with_name(path.name + f".rejected.{time.time_ns()}"))
            os.replace(temp, path)
            atomic_json(path.with_suffix(".json"), meta, self.root)
            self.primary_metadata[rel] = meta
            repaired.append(rel)
        return repaired

    def progress_key(self):
        points = []
        metadata = (
            self.primary_metadata
            if self.primary_metadata is not None
            else {rel: versions[0]["metadata"] for rel, versions in self.index["files"].items()}
        )
        for rel, m in sorted(metadata.items()):
            points.append([rel, m.get("cursor"), m.get("steps"), m.get("adapter_sha")])
        return hashlib.sha256(json.dumps(points, sort_keys=True).encode()).hexdigest()

    def launch(self):
        if matching_processes(self.root, self.run):
            return
        signature = [
            [str(p.relative_to(self.run)), p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(self.run.rglob("*.pt"))
        ]
        if self.state.get("blocked_primary_signature") == signature:
            self.save(
                status="attention_required", reason="Restart limit reached at unchanged checkpoint"
            )
            return
        freeze_check(self.root, self.run)
        with file_lock(self.run / "run.lock", self.root):
            if matching_processes(self.root, self.run) or (self.run / "STOP").exists():
                return
            repaired = self.repair()
        key = self.progress_key()
        attempts = self.state["retries"].get(key, 0)
        if attempts >= self.config.get("max_restarts_without_progress", 2):
            self.save(
                status="attention_required",
                reason="Restart limit reached at unchanged checkpoint",
                blocked_primary_signature=signature,
            )
            return
        # Persist the budget before starting a process, including across reboots.
        self.state["retries"][key] = attempts + 1
        self.save(status="restarting", restart_progress_key=key)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(time.time_ns())
        logs = self.backup / "logs"
        logs.mkdir(exist_ok=True)
        outpath, errpath = logs / (stamp + ".stdout.log"), logs / (stamp + ".stderr.log")
        env = os.environ.copy()
        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        guard(self.root)
        with outpath.open("xb") as out, errpath.open("xb") as err:
            self.child = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(self.root / "scripts/followup_federated.py"),
                    "run",
                    "--run",
                    str(self.run),
                ],
                cwd=self.root,
                env=env,
                stdout=out,
                stderr=err,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self.event("restart_launched", pid=self.child.pid, repaired=repaired, attempt=attempts + 1)
        self.save(
            status="running",
            controller_pid=self.child.pid,
            controller_created=psutil.Process(self.child.pid).create_time(),
            stdout=str(outpath),
            stderr=str(errpath),
            owns_launcher=True,
        )

    def update_owned_job(self, running):
        if not self.state.get("owns_launcher"):
            return
        own = any(
            p["pid"] == self.state.get("controller_pid")
            and p.get("created") == self.state.get("controller_created")
            for p in running
        )
        if running and not own:
            self.save(owns_launcher=False)
            return
        log = Path(self.state["stdout"])
        last = None
        if log.exists():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 65536))
                for line in reversed(stream.read().decode("utf-8", errors="replace").splitlines()):
                    try:
                        candidate = json.loads(line)
                        if isinstance(candidate, dict) and "event" in candidate:
                            last = candidate
                            break
                    except ValueError:
                        pass
        atomic_json(
            self.run / "JOB_STATUS.json",
            {
                "schema": "local-training-job/v1",
                "status": "running" if own else "stopped",
                "updated_at_utc": now(),
                "wrapper_pid": os.getpid(),
                "controller_pid": self.state.get("controller_pid"),
                "last_event": last,
                "stdout": self.state["stdout"],
                "stderr": self.state["stderr"],
                "planned_rounds": self.protocol["config"]["rounds"],
                "protocol_sha": self.protocol["sha256"],
                "cloud_used": False,
                "automatic_sleep_inhibited_while_running": True,
                "recovery_status": str(self.state_path),
                "research_scope_complete": False,
            },
            self.root,
        )

    def control_receipt(self, request, status, message, *, checks=None):
        safe = status == "paused_verified"
        value = {
            "schema": "followup-control-receipt/v1",
            "request_id": request["request_id"],
            "request_sha256": request["sha256"],
            "action": request["action"],
            "protocol_sha": self.protocol["sha256"],
            "run": str(self.run),
            "status": status,
            "shutdown_safe": safe,
            "checks": checks or {},
            "message": message,
            "updated_at_utc": now(),
        }
        atomic_json(
            self.backup / "control/receipts" / f"{request['request_id']}.json", value, self.root
        )
        hold = self.state.get("manual_hold")
        atomic_json(
            self.backup / "control/state.json",
            {
                "schema": "followup-control-state/v1",
                "protocol_sha": self.protocol["sha256"],
                "run": str(self.run),
                "manual_pause_request_id": hold["request"]["request_id"] if hold else None,
                "status": status,
                "shutdown_safe": safe,
                "updated_at_utc": now(),
                "guardian_pid": os.getpid(),
                "latest_receipt": value,
            },
            self.root,
        )

    def accept_controls(self):
        folder = self.backup / "control/requests"
        for path in sorted(folder.glob("*.json"), key=lambda p: (p.stat().st_mtime_ns, p.name)):
            try:
                request = read_json(path)
                ident = request.get("request_id", "")
                if (
                    not isinstance(ident, str)
                    or len(ident) != 32
                    or any(c not in "0123456789abcdef" for c in ident)
                    or path.stem != ident
                ):
                    raise ValueError("Malformed control request ID")
                body = {k: v for k, v in request.items() if k != "sha256"}
                expected = hashlib.sha256(
                    json.dumps(
                        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                    ).encode()
                ).hexdigest()
                if (
                    request.get("schema") != "followup-control-request/v1"
                    or request.get("sha256") != expected
                    or request.get("owner") != "manual-user"
                    or request.get("protocol_sha") != self.protocol["sha256"]
                    or Path(request.get("run", "")).resolve() != self.run
                    or request.get("action") not in ("pause", "resume")
                ):
                    raise ValueError("Control request identity or digest mismatch")
            except (ValueError, TypeError, AttributeError) as exc:
                # A torn or foreign request must not block a later valid pause.
                guard(self.root)
                rejected = self.backup / "control/rejected"
                rejected.mkdir(parents=True, exist_ok=True)
                os.replace(path, rejected / (path.name + "." + str(time.time_ns())))
                self.event("control_request_rejected", file=path.name, reason=str(exc))
                continue
            if ident in self.state.get("processed_controls", []):
                continue
            if request["action"] == "pause":
                if self.state.get("manual_hold"):
                    if self.state["manual_hold"]["request"]["request_id"] == ident:
                        self.ensure_manual_stop()
                        self.control_receipt(
                            request, "pause_requested", "기존 중단 요청의 저장·검증을 이어갑니다."
                        )
                    else:
                        self.control_receipt(
                            request,
                            "rejected",
                            "이미 중단 요청이 있습니다. 현재 중단 상태를 확인하세요.",
                        )
                else:
                    token = {
                        "owner": "manual-user",
                        "request_id": ident,
                        "protocol_sha": self.protocol["sha256"],
                    }
                    self.save(manual_hold={"request": request, "stop_token": token, "ready": False})
                    self.ensure_manual_stop()
                    self.control_receipt(
                        request,
                        "pause_requested",
                        "저장 후 중단을 요청했습니다. 아직 전원을 끄지 마세요.",
                    )
            else:
                hold = self.state.get("manual_hold")
                if (
                    not hold
                    or request.get("expected_pause_request_id") != hold["request"]["request_id"]
                ):
                    self.control_receipt(
                        request, "rejected", "현재 중단 요청과 연결되지 않은 재개 요청입니다."
                    )
                elif not hold.get("ready") or matching_processes(self.root, self.run):
                    self.control_receipt(
                        request, "blocked", "중단·복구 사본 검증이 아직 끝나지 않았습니다."
                    )
                else:
                    try:
                        self.release_manual_hold(request, hold)
                    except Exception as exc:
                        self.control_receipt(
                            request, "blocked", "재개 검증을 완료하지 못했습니다: " + str(exc)
                        )
            self.state["processed_controls"] = self.state.get("processed_controls", []) + [ident]
            self.save()

    def release_manual_hold(self, request, hold):
        freeze_check(self.root, self.run)
        with file_lock(self.run / "run.lock", self.root):
            if matching_processes(self.root, self.run):
                raise RuntimeError("Training started while resume was being checked")
            self.repair()
            self.verify_shadow_current()
            try:
                current = read_json(self.run / "STOP")
            except (ValueError, OSError):
                current = None
            if current not in (hold["stop_token"], self.state.get("owned_stop")) or current is None:
                self.control_receipt(
                    request, "blocked", "다른 주체가 만든 STOP은 삭제하지 않습니다."
                )
                return
            key = self.progress_key()
            previous_attempts = self.state["retries"].get(key, 0)
            guard(self.root)
            (self.run / "STOP").unlink()
            # Only an explicit verified user resume grants a fresh retry budget.
            self.state["retries"][key] = 0
            self.event(
                "manual_resume_authorized",
                request_id=request["request_id"],
                previous_attempts=previous_attempts,
            )
            self.save(manual_hold=None, owned_stop=None, blocked_primary_signature=None)
            self.control_receipt(
                request,
                "resume_released",
                "중단 상태를 해제했습니다. 자원 확인 뒤 같은 지점에서 재개합니다.",
                checks={
                    k: True
                    for k in [
                        "manual_stop_ownership_verified",
                        "frozen_verified",
                        "checkpoints_verified",
                        "backup_latest_verified",
                    ]
                },
            )

    def ensure_manual_stop(self):
        hold = self.state.get("manual_hold")
        if not hold or (self.run / "STOP").exists():
            return
        guard(self.root)
        try:
            with (self.run / "STOP").open("x", encoding="utf-8") as stream:
                json.dump(hold["stop_token"], stream)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError:
            pass

    def primary_signature(self):
        return [
            [str(p.relative_to(self.run)), p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(self.run.rglob("*.pt"))
        ]

    def verify_shadow_current(self):
        for path in sorted(self.run.rglob("*.pt")):
            rel = path.relative_to(self.run).as_posix()
            versions = self.index["files"].get(rel, [])
            actual = digest(path)
            if not any(
                v["sha256"] == actual
                and (self.backup / "objects" / v["object"]).exists()
                and digest(self.backup / "objects" / v["object"]) == actual
                for v in versions
            ):
                raise ValueError(f"Latest checkpoint backup not verified: {rel}")

    def verify_manual_pause(self, running):
        hold = self.state["manual_hold"]
        self.ensure_manual_stop()
        if running:
            hold["ready"] = False
            self.save(status="manual_pause_requested")
            self.control_receipt(
                hold["request"],
                "pause_requested",
                "저장·종료를 기다리고 있습니다. 아직 전원을 끄지 마세요.",
            )
            return
        if not recovery_ready(resources(self.run, self.backup)):
            self.save(status="manual_pause_waiting_for_resources")
            self.control_receipt(
                hold["request"], "blocked", "백업 검증에 필요한 메모리·디스크 여유를 기다립니다."
            )
            return
        try:
            freeze_check(self.root, self.run)
            with file_lock(self.run / "run.lock", self.root):
                if matching_processes(self.root, self.run):
                    raise RuntimeError("Live training process remains")
                signature = self.primary_signature()
                if not hold.get("ready") or hold.get("verified_signature") != signature:
                    self.repair()
                    self.snapshot()
                # Persisted readiness is not proof that a shadow survived a reboot.
                # Verify bytes again before issuing another shutdown-safe receipt.
                self.verify_shadow_current()
                hold.update(ready=True, verified_signature=self.primary_signature())
                self.save(status="manually_paused")
                self.control_receipt(
                    hold["request"],
                    "paused_verified",
                    "학습 프로세스 종료와 체크포인트·별도 디스크 사본을 확인했습니다. Windows 종료 후 컴퓨터를 옮겨도 됩니다.",
                    checks={
                        k: True
                        for k in [
                            "training_processes_absent",
                            "run_lock_acquired",
                            "frozen_verified",
                            "checkpoints_verified",
                            "backup_latest_verified",
                        ]
                    },
                )
        except Exception as exc:
            hold["ready"] = False
            self.save(status="manual_pause_verification_failed")
            self.control_receipt(
                hold["request"], "blocked", "종료 안전 확인이 끝나지 않았습니다: " + str(exc)
            )

    def review_completed_rounds(self):
        output = self.config.get("round_review_output")
        if not output:
            return
        try:
            paths = sorted((self.run / "validation").glob("round_*/score.json"))
            signature = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
            if signature == self._round_review_signature:
                return
            from followup_analysis.progress import build_report
            from followup_analysis.round_review import build_round_review, write_round_review

            review = build_round_review(build_report(self.run, self.root))
            result = write_round_review(review, output, self.root)
            if not review["integrity_issues"]:
                self._round_review_signature = signature
            summary = {
                k: review[k]
                for k in (
                    "completed_training_rounds",
                    "recommendation",
                    "needs_review",
                    "automatic_stop",
                )
            }
            if result["changed"]:
                self.event("round_review_updated", **summary)
            self.save(round_review={**summary, "path": result["path"]}, round_review_warning=None)
        except Exception as exc:
            # Analysis must never kill, relaunch, pause, or defeat recovery of the trainer.
            self.save(round_review_warning=str(exc))

    def refresh_live_charts(self):
        output = self.config.get("live_charts_output")
        if not output:
            return
        try:
            paths = sorted((self.run / "validation").glob("round_*/score.json"))
            paths += sorted(self.run.glob("round_*/*.json"))
            signature = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
            if signature == self._live_charts_signature:
                return
            from followup_analysis.progress import build_report
            from followup_analysis.live_charts import write_live_charts

            report = build_report(self.run, self.root)
            result = write_live_charts(report, output, self.root)
            if not report["integrity_issues"]:
                self._live_charts_signature = signature
            if result["changed"]:
                self.event("live_charts_updated", **result)
            self.save(live_charts=result, live_charts_warning=None)
        except Exception as exc:
            # Visualization failures never affect training or checkpoint recovery.
            self.save(live_charts_warning=str(exc))

    def tick(self):
        guard(self.root)
        if (self.backup / "DISABLE").exists():
            self.save(status="disabled")
            return False
        self.accept_controls()
        running = matching_processes(self.root, self.run)
        if self.state.get("manual_hold"):
            self.verify_manual_pause(running)
            return True
        r = resources(self.run, self.backup)
        reason = pressure_reason(r)
        self.state["pressure_polls"] = self.state.get("pressure_polls", 0) + 1 if reason else 0
        self.state["healthy_polls"] = (
            self.state.get("healthy_polls", 0) + 1 if recovery_ready(r) else 0
        )
        if (self.state["pressure_polls"] >= 3 or immediate_pressure(r)) and running:
            self.stop_for_pressure(reason)
        self.save(resources=r, training_processes=running)
        self.update_owned_job(running)
        if r["ram_available"] >= 6 * GIB and not reason:
            self.review_completed_rounds()
            self.refresh_live_charts()
        # Byte copies use a 1 MiB buffer; full validation has its own guarded budget.
        if running:
            self.snapshot()
        if running:
            self.save(status="observing_training", reason=reason)
            return True
        progress = read_json(self.run / "progress.json", {})
        if progress.get("status") == "complete" and progress.get("final_test_complete"):
            if not recovery_ready(resources(self.run, self.backup)):
                self.save(status="waiting_for_resources", reason="Completion verification deferred")
                return True
            with file_lock(self.run / "run.lock", self.root):
                if matching_processes(self.root, self.run):
                    return True
                self.repair()
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(self.root / "scripts/guard_followup_training.py"),
                    "verify-complete",
                    "--config",
                    self.config["config_path"],
                ],
                cwd=self.root,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                self.save(
                    status="attention_required",
                    reason="Completion receipt invalid",
                    error=result.stderr[-1500:],
                )
                return True
            if r["ram_available"] >= 6 * GIB and not reason:
                self.snapshot()
            startup = self.config.get("startup_file")
            if (
                startup
                and Path(startup).exists()
                and digest(startup) == self.config.get("startup_sha256")
            ):
                guard(self.root)
                Path(startup).unlink()
            self.save(status="complete", reason=None)
            return False
        if (self.run / "STOP").exists():
            if self.state["healthy_polls"] >= 3 and self.release_owned_stop():
                self.event("resource_pause_released")
            else:
                self.save(
                    status="paused", reason="STOP exists; external/manual STOP is never removed"
                )
                return True
        if self.state["healthy_polls"] < 3:
            self.save(status="waiting_for_resources")
            return True
        if self.child is not None and self.child.poll() is None:
            return True
        # A dead trainer may have left a corrupt primary; repair precedes snapshot.
        self.launch()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["watch", "once", "inspect", "verify-complete"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--relative")
    args = parser.parse_args()
    config = read_json(args.config)
    config["config_path"] = str(args.config.resolve())
    root = Path(config["root"])
    os.chdir(root)
    if args.action == "inspect":
        p = read_json(Path(config["run"]) / "protocol.json")
        expectations = read_json(Path(config["backup"]) / "resume_expectations.json")
        if expectations is None:
            raise ValueError("Resume row binding missing")
        print(
            json.dumps(
                inspect_checkpoint(
                    args.checkpoint, p, args.relative, run=config["run"], expectations=expectations
                ),
                ensure_ascii=False,
            )
        )
        return
    if args.action == "verify-complete":
        from scripts.followup_federated import load_protocol, read_global, final_evaluation_context
        from vlm.followup_runtime import read_validation_cache, validation_binding
        from followup_analysis.progress import build_report

        run = Path(config["run"])
        p = load_protocol(run)
        progress = read_json(run / "progress.json")
        n = p["config"]["rounds"]
        if (
            progress.get("protocol_sha") != p["sha256"]
            or progress.get("completed_rounds") != n
            or progress.get("planned_rounds") != n
            or progress.get("status") != "complete"
            or not progress.get("final_test_complete")
        ):
            raise ValueError("Completion scope mismatch")
        state = read_global(run, p, n)
        _, test_protocol = final_evaluation_context(p)
        ids = {s["image_id"] for s in test_protocol["validation_selection"]}
        if (
            read_validation_cache(run / "final_test", validation_binding(test_protocol, state), ids)
            is None
        ):
            raise ValueError("Final evaluation cache is incomplete or unbound")
        report = build_report(run, root)
        if not report["full_run_complete"] or report["integrity_issues"]:
            raise ValueError("Full round-by-round completion chain is incomplete or inconsistent")
        print(json.dumps({"verified": True, "rounds": n, "protocol_sha": p["sha256"]}))
        return
    guard(root)
    supervisor = Supervisor(config)
    with file_lock(supervisor.backup / "supervisor.lock", root):
        if os.name == "nt":
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            while True:
                try:
                    proceed = supervisor.tick()
                except Exception as exc:
                    # Never kill a running trainer on monitor failure.
                    try:
                        supervisor.save(status="attention_required", error=repr(exc))
                    except Exception:
                        pass
                    proceed = True
                if args.action == "once" or not proceed:
                    break
                time.sleep(config.get("poll_seconds", 30))
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
