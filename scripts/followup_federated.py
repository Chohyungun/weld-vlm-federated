"""Run sequential clients, aggregate their adapters and evaluate each global round.

Commands (from repository root):
  python scripts/followup_federated.py prepare --run outputs/followup_u/full_r10
  python scripts/followup_federated.py run --run outputs/followup_u/full_r10
For guardian-managed runs, use control_followup_training.py for pause/resume.
Keep the original checkout unchanged until its registered run has finished.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl.followup import (
    adapter_digest,
    aggregate_clients,
    guard,
    read_checkpoint,
    run_lock,
    save_checkpoint,
    save_json,
    train_client,
)

PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
CLIENTS = ("C1", "C2", "C3")


from fl.followup_protocol import (
    versions as versions,
    source_hashes as source_hashes,
    all_pairs as all_pairs,
    groups_for as groups_for,
    prepare as prepare,
    load_protocol as load_protocol,
    final_evaluation_context as final_evaluation_context,
)


def global_path(run, round_number):
    return run / "global" / f"round_{round_number:02d}.pt"


def read_global(run, protocol, number):
    state = read_checkpoint(global_path(run, number))
    if (
        state["protocol_sha"] != protocol["sha256"]
        or state["round"] != number
        or state["adapter_sha"] != adapter_digest(state["adapter"])
    ):
        raise ValueError("Global checkpoint identity mismatch")
    return state


def worker(run, action, round_number, client):
    import torch
    from vlm.followup_runtime import QwenBackend, validate_round
    from fl.seeding import deterministic_torch

    protocol = load_protocol(run)
    cfg = protocol["config"]
    deterministic_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    save_json(
        run / "runtime" / f"{time.time_ns()}_{os.getpid()}.json",
        {
            "action": action,
            "round": round_number,
            "client": client,
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "versions": versions(),
            "protocol_sha": protocol["sha256"],
        },
        repo=ROOT,
    )
    backend = QwenBackend(cfg)
    stop = lambda: (run / "STOP").exists()
    if action == "initial":
        path = global_path(run, 0)
        if path.exists():
            raise ValueError("Initial model already exists")
        state = backend.adapter()
        initial = {
            "schema": "followup-global/v1",
            "protocol_sha": protocol["sha256"],
            "round": 0,
            "parent_sha": None,
            "adapter": state,
            "adapter_sha": adapter_digest(state),
        }
        save_checkpoint(path, initial, repo=ROOT)
        save_json(
            path.with_suffix(".json"),
            {k: v for k, v in initial.items() if k != "adapter"},
            repo=ROOT,
        )
    else:
        groups, val = groups_for(protocol)
        if action == "client":
            previous = read_global(run, protocol, round_number - 1)
            train_client(
                backend,
                groups[client],
                previous["adapter"],
                cfg,
                protocol_sha=protocol["sha256"],
                round_index=round_number - 1,
                client=client,
                path=run / f"round_{round_number:02d}" / f"{client}.pt",
                repo=ROOT,
                stop_requested=stop,
            )
        elif action == "validate":
            state = read_global(run, protocol, round_number)
            validate_round(
                backend,
                val,
                protocol["validation_selection"],
                state,
                protocol,
                folder=run / "validation" / f"round_{round_number:02d}",
                repo=ROOT,
                stop_requested=stop,
            )
        elif action == "test":
            if round_number != cfg["rounds"]:
                raise ValueError("Test reserved for final round")
            test_rows, test_protocol = final_evaluation_context(protocol)
            state = read_global(run, protocol, round_number)
            validate_round(
                backend,
                test_rows,
                test_protocol["validation_selection"],
                state,
                test_protocol,
                folder=run / "final_test",
                repo=ROOT,
                stop_requested=stop,
            )
        else:
            raise ValueError("Unknown worker action")


def run_experiment(run):
    from vlm.followup_runtime import read_validation_cache, validation_binding

    with run_lock(run, repo=ROOT):
        protocol = load_protocol(run, check_images=True)
        cfg = protocol["config"]
        groups, _ = groups_for(protocol)
        selected_ids = {v["image_id"] for v in protocol["validation_selection"]}

        def validated(number):
            state = read_global(run, protocol, number)
            return (
                read_validation_cache(
                    run / "validation" / f"round_{number:02d}",
                    validation_binding(protocol, state),
                    selected_ids,
                )
                is not None
            )

        def launch(action, number=0, client="C1"):
            guard(ROOT)
            if (run / "STOP").exists():
                raise InterruptedError("STOP requested")
            # Keep room for a temporary atomic copy and all retained adapters.
            if shutil.disk_usage(run).free < 4 * 1024**3:
                raise RuntimeError("Less than 4 GiB free; checkpoint storage needs attention")
            cmd = [
                sys.executable,
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "worker",
                "--run",
                str(run),
                "--action",
                action,
                "--round",
                str(number),
                "--client",
                client,
            ]
            print(
                json.dumps(
                    {"event": "starting", "action": action, "round": number, "client": client}
                ),
                flush=True,
            )
            start = time.perf_counter()
            result = subprocess.run(cmd, cwd=ROOT)
            save_json(
                run / "runtime" / f"controller_{time.time_ns()}.json",
                {
                    "action": action,
                    "round": number,
                    "client": client,
                    "returncode": result.returncode,
                    "wall_seconds": time.perf_counter() - start,
                    "protocol_sha": protocol["sha256"],
                },
                repo=ROOT,
            )
            if result.returncode == 75:
                raise InterruptedError("Worker saved a pause checkpoint")
            result.check_returncode()

        if not global_path(run, 0).exists():
            launch("initial")
        read_global(run, protocol, 0)
        if not validated(0):
            launch("validate", 0)
        if not validated(0):
            raise ValueError("Initial validation did not produce a verified result")
        for number in range(1, cfg["rounds"] + 1):
            previous = read_global(run, protocol, number - 1)
            results = {}
            for client in CLIENTS:
                path = run / f"round_{number:02d}" / f"{client}.pt"
                saved = read_checkpoint(path) if path.exists() else None
                if saved is None or saved["status"] != "complete":
                    if global_path(run, number).exists():
                        raise ValueError(
                            "Published global round is missing a completed client checkpoint"
                        )
                    launch("client", number, client)
                    saved = read_checkpoint(path)
                # The completion fast path must enforce the same row/order binding as resume.
                from fl.followup import client_identity, shuffled_order

                order = shuffled_order(
                    len(groups[client]),
                    seed=cfg["seed"],
                    round_index=number - 1,
                    client=client,
                    epochs=cfg["local_epochs"],
                )
                expected = client_identity(
                    protocol["sha256"],
                    number - 1,
                    client,
                    groups[client],
                    previous["adapter"],
                    order,
                )
                expected_steps = (
                    (len(groups[client]) + cfg["grad_accum"] - 1) // cfg["grad_accum"]
                ) * cfg["local_epochs"]
                if (
                    saved["identity"] != expected
                    or saved["cursor"] != len(order)
                    or saved["steps"] != expected_steps
                ):
                    raise ValueError("Completed client accounting/identity mismatch")
                expected_tokens = cfg["expected_tokens"].get(client)
                if (
                    expected_tokens is not None
                    and saved["supervised_tokens"] != expected_tokens * cfg["local_epochs"]
                ):
                    raise ValueError("Completed client token count mismatch")
                results[client] = saved
            combined = aggregate_clients(
                results,
                previous["adapter"],
                clients=CLIENTS,
                protocol_sha=protocol["sha256"],
                round_index=number - 1,
                weighting=cfg.get("aggregation_weighting", "tokens"),
            )
            path = global_path(run, number)
            if path.exists():
                existing = read_global(run, protocol, number)
                if (
                    existing["adapter_sha"] != combined["adapter_sha"]
                    or existing["parent_sha"] != previous["adapter_sha"]
                ):
                    raise ValueError("Global checkpoint differs from completed client aggregate")
            else:
                save_checkpoint(path, combined, repo=ROOT)
                save_json(
                    path.with_suffix(".json"),
                    {k: v for k, v in combined.items() if k != "adapter"},
                    repo=ROOT,
                )
            del results, combined, previous
            if not validated(number):
                launch("validate", number)
            if not validated(number):
                raise ValueError("Round validation did not produce a verified result")
            save_json(
                run / "progress.json",
                {
                    "completed_rounds": number,
                    "planned_rounds": cfg["rounds"],
                    "protocol_sha": protocol["sha256"],
                    "status": (
                        "training_complete_final_test_pending"
                        if "final_evaluation" in protocol
                        else "complete"
                    )
                    if number == cfg["rounds"]
                    else "running",
                    "research_scope_complete": False,
                },
                repo=ROOT,
            )
        if "final_evaluation" in protocol:
            _, test_protocol = final_evaluation_context(protocol)
            state = read_global(run, protocol, cfg["rounds"])
            binding = validation_binding(test_protocol, state)
            expected_ids = {s["image_id"] for s in test_protocol["validation_selection"]}
            if read_validation_cache(run / "final_test", binding, expected_ids) is None:
                launch("test", cfg["rounds"])
            if read_validation_cache(run / "final_test", binding, expected_ids) is None:
                raise ValueError("Final full-test result missing")
            save_json(
                run / "progress.json",
                {
                    "completed_rounds": cfg["rounds"],
                    "planned_rounds": cfg["rounds"],
                    "protocol_sha": protocol["sha256"],
                    "status": "complete",
                    "final_test_complete": True,
                    "research_scope_complete": False,
                },
                repo=ROOT,
            )
        print(
            json.dumps(
                {"event": "run_complete", "rounds": cfg["rounds"], "research_scope_complete": False}
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--dataset", type=Path, help="New corrected dataset directory with READY.json"
    )
    parser.add_argument("--action", choices=("initial", "client", "validate", "test"))
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--client", choices=CLIENTS, default="C1")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    run = args.run.resolve()
    allowed = (ROOT / "outputs/followup_u").resolve()
    if not run.is_relative_to(allowed) or run == allowed:
        raise ValueError("Run must be a named directory under outputs/followup_u")
    if args.command == "prepare":
        with run_lock(run, repo=ROOT):
            prepare(run, args.smoke, args.dataset)
    elif args.command == "run":
        run_experiment(run)
    else:
        if args.action is None:
            raise ValueError("Worker action required")
        worker(run, args.action, args.round, args.client)


if __name__ == "__main__":
    try:
        main()
    except InterruptedError as exc:
        print(json.dumps({"event": "paused", "reason": str(exc)}), flush=True)
        raise SystemExit(75)
