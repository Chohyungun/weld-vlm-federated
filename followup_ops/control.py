"""Submit pause/resume requests and verify the guardian receipt."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

import psutil

ROOT = Path(__file__).resolve().parents[1]
from followup_ops.recovery import freeze_check, guard, matching_processes

PAUSE_CHECKS = (
    "training_processes_absent",
    "run_lock_acquired",
    "frozen_verified",
    "checkpoints_verified",
    "backup_latest_verified",
)
RESUME_CHECKS = (
    "manual_stop_ownership_verified",
    "frozen_verified",
    "checkpoints_verified",
    "backup_latest_verified",
)
FINAL_FAILURES = {"blocked", "rejected"}


def canonical_digest(value):
    body = {k: v for k, v in value.items() if k != "sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default


def default_config():
    value = os.environ.get("WELD_RECOVERY_CONFIG")
    return Path(value).expanduser() if value else None


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("복구 감시기 설정 파일을 찾을 수 없습니다.")
    config["config_path"] = str(path)
    root, run = Path(config["root"]).resolve(), Path(config["run"]).resolve()
    if root != ROOT or not run.is_relative_to(root / "outputs/followup_u"):
        raise ValueError("현재 프로젝트의 학습 경로가 아닙니다.")
    if not re.fullmatch("[0-9a-f]{64}", config.get("protocol_sha", "")):
        raise ValueError("학습 설정 지문 형식이 올바르지 않습니다.")
    protocol = freeze_check(root, run)
    if protocol["sha256"] != config["protocol_sha"]:
        raise ValueError("학습 설정 지문이 일치하지 않습니다.")
    return config


def control_root(config):
    return Path(config["backup"]) / "control"


def validate_request(request, config, *, filename=None):
    if not isinstance(request, dict) or request.get("schema") != "followup-control-request/v1":
        raise ValueError("잘못된 조작 요청 형식입니다.")
    identifier = request.get("request_id", "")
    if not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("조작 요청 ID가 올바르지 않습니다.")
    if filename is not None and Path(filename).name != identifier + ".json":
        raise ValueError("조작 요청 ID와 파일명이 다릅니다.")
    if request.get("sha256") != canonical_digest(request):
        raise ValueError("조작 요청 내용의 지문이 다릅니다.")
    if (
        request.get("action") not in ("pause", "resume")
        or request.get("owner") != "manual-user"
        or request.get("protocol_sha") != config["protocol_sha"]
        or Path(request.get("run", "")).resolve() != Path(config["run"]).resolve()
    ):
        raise ValueError("조작 요청의 대상 학습이 다릅니다.")
    if request["action"] == "resume":
        pause_id = request.get("expected_pause_request_id")
        if not isinstance(pause_id, str) or not re.fullmatch("[0-9a-f]{32}", pause_id):
            raise ValueError("재개할 수동 중지 요청을 확인할 수 없습니다.")


def make_request(config, action, *, state=None, identifier=None):
    if action not in ("pause", "resume"):
        raise ValueError("지원하지 않는 요청입니다.")
    request = {
        "schema": "followup-control-request/v1",
        "request_id": identifier or uuid.uuid4().hex,
        "action": action,
        "owner": "manual-user",
        "protocol_sha": config["protocol_sha"],
        "run": str(Path(config["run"]).resolve()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if action == "resume":
        state = state or {}
        if (
            state.get("protocol_sha") != config["protocol_sha"]
            or Path(state.get("run", "")).resolve() != Path(config["run"]).resolve()
        ):
            raise ValueError("현재 학습의 수동 중지 기록을 확인할 수 없습니다.")
        request["expected_pause_request_id"] = state.get("manual_pause_request_id")
    request["sha256"] = canonical_digest(request)
    validate_request(request, config)
    return request


def publish_request(config, request):
    """A complete fsynced JSON becomes visible in one exclusive hard-link operation."""
    validate_request(request, config)
    root = Path(config["root"])
    folder = control_root(config) / "requests"
    guard(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (request["request_id"] + ".json")
    temp = folder / ("." + request["request_id"] + "." + uuid.uuid4().hex + ".tmp")
    try:
        guard(root)
        with temp.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(request, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        guard(root)
        os.link(temp, path)  # No overwrite even if another caller uses this ID.
    finally:
        if temp.exists():
            guard(root)
            temp.unlink()
    return path


def guardian_processes(config, processes=None):
    if processes is None:
        processes = psutil.process_iter(["pid", "create_time", "cmdline", "name"])
    found = []
    for item in processes:
        try:
            value = item if isinstance(item, dict) else item.info
            cmd = value.get("cmdline") or []
            if not cmd and "python" in (value.get("name") or "").lower():
                raise RuntimeError(
                    "Python 프로세스 확인이 불가능해 감시기를 새로 시작하지 않습니다."
                )
            if (
                not any(Path(arg).name.lower() == "guard_followup_training.py" for arg in cmd)
                or "watch" not in cmd
            ):
                continue
            if "--config" not in cmd:
                continue
            index = cmd.index("--config")
            if index + 1 >= len(cmd):
                continue
            target = Path(cmd[index + 1])
            if not target.is_absolute():
                target = Path(config["root"]) / target
            if target.resolve() == Path(config["config_path"]).resolve():
                found.append({"pid": value["pid"], "created": value.get("create_time")})
        except psutil.NoSuchProcess:
            continue
        except (OSError, psutil.Error) as error:
            raise RuntimeError("감시기 프로세스 목록을 확인하지 못했습니다.") from error
    return found


def start_registered_guardian(config, *, inventory=guardian_processes, launcher=subprocess.Popen):
    if inventory(config):
        return "already_running"
    if (Path(config["backup"]) / "DISABLE").exists():
        raise RuntimeError(
            "감시기가 사용 중지되어 있습니다. 요청은 보존했고 자동으로 해제하지 않았습니다."
        )
    startup = Path(config.get("startup_file", ""))
    expected = config.get("startup_sha256")
    if (
        not expected
        or not startup.is_file()
        or hashlib.sha256(startup.read_bytes()).hexdigest() != expected
    ):
        raise RuntimeError(
            "등록된 감시기 시작 파일의 지문을 확인할 수 없습니다. 요청은 보존했습니다."
        )
    if os.name != "nt":
        raise RuntimeError("등록된 감시기 시작은 Windows에서만 지원합니다.")
    guard(Path(config["root"]))
    launcher(
        [
            str(Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/wscript.exe"),
            str(startup),
        ],
        cwd=config["root"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return "startup_requested"


def validate_receipt(receipt, request, config):
    if not isinstance(receipt, dict) or receipt.get("schema") != "followup-control-receipt/v1":
        raise ValueError("감시기 확인서 형식이 올바르지 않습니다.")
    if (
        receipt.get("request_id") != request["request_id"]
        or receipt.get("action") != request["action"]
        or receipt.get("request_sha256") != request["sha256"]
        or receipt.get("protocol_sha") != config["protocol_sha"]
        or Path(receipt.get("run", "")).resolve() != Path(config["run"]).resolve()
    ):
        raise ValueError("다른 요청의 확인서는 현재 조작에 사용할 수 없습니다.")


def pending_resume(config, pause_id):
    for path in (control_root(config) / "requests").glob("*.json"):
        item = read_json(path)
        validate_request(item, config, filename=path)
        if item["action"] == "resume" and item["expected_pause_request_id"] == pause_id:
            reply = read_json(control_root(config) / "receipts" / (item["request_id"] + ".json"))
            if reply is not None:
                validate_receipt(reply, item, config)
            if reply is None or reply.get("status") not in FINAL_FAILURES:
                return True
    return False


def verified_pause(receipt, request, config, state, running, *, resume_pending=False):
    validate_receipt(receipt, request, config)
    pause_id = receipt.get("manual_pause_request_id", request["request_id"])
    return (
        request["action"] == "pause"
        and receipt.get("status") == "paused_verified"
        and receipt.get("shutdown_safe") is True
        and all(receipt.get("checks", {}).get(k) is True for k in PAUSE_CHECKS)
        and not running
        and not resume_pending
        and isinstance(state, dict)
        and state.get("manual_pause_request_id") == pause_id
        and state.get("status") == "paused_verified"
        and state.get("shutdown_safe") is True
        and state.get("latest_receipt") == receipt
        and state.get("protocol_sha") == config["protocol_sha"]
        and Path(state.get("run", "")).resolve() == Path(config["run"]).resolve()
    )


def wait_for_receipt(
    config,
    request,
    seconds,
    *,
    interval=2,
    clock=time.monotonic,
    sleep=time.sleep,
    running_processes=matching_processes,
):
    deadline = clock() + seconds
    path = control_root(config) / "receipts" / (request["request_id"] + ".json")
    while True:
        receipt = read_json(path)
        if receipt is not None:
            validate_receipt(receipt, request, config)
            status = receipt.get("status")
            if status in FINAL_FAILURES:
                return "blocked", receipt
            if request["action"] == "pause":
                state = read_json(control_root(config) / "state.json", {})
                running = running_processes(Path(config["root"]), Path(config["run"]))
                pause_id = receipt.get("manual_pause_request_id", request["request_id"])
                if verified_pause(
                    receipt,
                    request,
                    config,
                    state,
                    running,
                    resume_pending=pending_resume(config, pause_id),
                ):
                    return "paused_verified", receipt
            elif status in ("resume_released", "running") and all(
                receipt.get("checks", {}).get(k) is True for k in RESUME_CHECKS
            ):
                if status == "running" and not running_processes(
                    Path(config["root"]), Path(config["run"])
                ):
                    return "resume_released", receipt
                return status, receipt
        remaining = deadline - clock()
        if remaining <= 0:
            return "pending", receipt
        sleep(min(interval, remaining))


def show_status(config):
    state = read_json(control_root(config) / "state.json", {})
    running = matching_processes(Path(config["root"]), Path(config["run"]))
    pause_id = state.get("manual_pause_request_id")
    if isinstance(pause_id, str) and re.fullmatch("[0-9a-f]{32}", pause_id):
        request = read_json(control_root(config) / "requests" / (pause_id + ".json"))
        receipt = read_json(control_root(config) / "receipts" / (pause_id + ".json"))
        if request and receipt:
            validate_request(request, config)
            if verified_pause(
                receipt,
                request,
                config,
                state,
                running,
                resume_pending=pending_resume(config, pause_id),
            ):
                print("학습이 안전하게 멈춰 있습니다. 컴퓨터를 종료해도 됩니다.")
                print(
                    "다시 로그인해도 수동 중지는 유지됩니다. 이어서 하려면 학습 재개를 실행하세요."
                )
                return 0
        print("수동 중지를 확인하는 중입니다. 아직 컴퓨터를 끄지 마세요.")
        return 2
    print(
        "학습 프로세스가 실행 중입니다."
        if running
        else "학습 프로세스가 없습니다. 안전한 중지 확인서는 아직 확인되지 않았습니다."
    )
    print("감시기: " + ("실행 중" if guardian_processes(config) else "실행 확인 필요"))
    return 0 if running else 2


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="학습 중지·재개를 요청하고 저장 확인서를 기다립니다."
    )
    parser.add_argument("--config", type=Path, default=default_config())
    parser.add_argument("--action", required=True, choices=["pause", "resume", "status"])
    parser.add_argument("--wait-seconds", type=float, default=600)
    args = parser.parse_args(argv)
    if args.config is None:
        parser.error("--config 또는 WELD_RECOVERY_CONFIG로 감시기 설정을 지정하세요.")
    if not 0 <= args.wait_seconds <= 86400:
        parser.error("--wait-seconds는 0~86400 사이여야 합니다.")
    try:
        config = load_config(args.config)
        if args.action == "status":
            return show_status(config)
        state = read_json(control_root(config) / "state.json", {})
        request = make_request(config, args.action, state=state)
        path = publish_request(config, request)
        print(
            "일시중지를 요청했습니다. 저장과 백업 확인을 기다립니다."
            if args.action == "pause"
            else "학습 재개를 요청했습니다. 기존 중지 기록과 저장 파일을 확인합니다.",
            flush=True,
        )
        print("요청 기록: " + str(path), flush=True)
        start_registered_guardian(config)
        status, receipt = wait_for_receipt(config, request, args.wait_seconds)
        if status == "paused_verified":
            print("학습이 안전하게 멈췄습니다. 컴퓨터를 종료해도 됩니다.")
            print("로그인 후에도 멈춘 상태를 유지합니다. 이어서 하려면 학습 재개를 실행하세요.")
            return 0
        if status == "resume_released":
            print("수동 중지 설정을 해제했습니다. 감시기가 자원 상태를 확인한 뒤 재개합니다.")
            print("실제 학습 실행 여부는 상태 확인에서 볼 수 있습니다.")
            return 0
        if status == "running":
            print("학습 재개를 확인했습니다. 저장된 지점부터 이어갑니다.")
            return 0
        if status == "blocked":
            print(
                "요청을 완료하지 못했습니다: "
                + str(
                    receipt.get("message") or receipt.get("reason") or "감시기 확인이 필요합니다."
                )
            )
            print("안전한 종료는 확인되지 않았습니다. 프로세스를 강제로 종료하지 않았습니다.")
            return 3
        print("확인 대기 시간이 지났습니다. 요청은 남아 있으며 계속 처리됩니다.")
        print("안전한 종료는 아직 확인되지 않았습니다. 상태 확인을 실행하고 기다려 주세요.")
        return 2
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print("처리하지 못했습니다: " + str(error), file=sys.stderr)
        print(
            "안전한 종료를 확인하지 못했습니다. STOP 파일을 직접 지우거나 프로세스를 강제로 종료하지 마세요.",
            file=sys.stderr,
        )
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
