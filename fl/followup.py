"""Resumable, sequential federated experiments, separate from the frozen main study.

Checkpoint only after optimizer updates: there are no unsaved accumulated
gradients at a checkpoint boundary. Client optimizer state resets on a new
round, but is restored when continuing the same client. Global LR does not reset.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from vlm.loss_norm import rescale_grads_
from vlm.schedule import cosine_lr


from followup_core import hashing

digest_json = hashing.json_digest
file_sha = hashing.file_digest


def guard(repo):
    if any((Path(repo) / ".git" / name).exists() for name in ("CTO_GATE_OPEN", "MERGE_HEAD")):
        raise RuntimeError("Repository write gate or merge is active")


def atomic_write(path, write, *, repo):
    guard(repo)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    guard(repo)
    os.replace(tmp, path)


def save_json(path, value, *, repo):
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    atomic_write(path, lambda f: f.write(raw), repo=repo)


def save_checkpoint(path, value, *, repo):
    atomic_write(path, lambda f: torch.save(value, f), repo=repo)


def read_checkpoint(path):
    # Only locally created run files, never checkpoints supplied by outsiders.
    return torch.load(path, map_location="cpu", weights_only=False)


@contextlib.contextmanager
def run_lock(root, *, repo):
    """OS lock releases on process death; stale lock files are harmless."""
    guard(repo)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "run.lock", "a+b") as f:
        f.seek(0)
        if not f.read(1):
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def adapter_digest(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        h.update(digest_json([key, str(t.dtype), list(t.shape)]).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def check_adapter(state, reference):
    if set(state) != set(reference):
        raise ValueError("Adapter keys changed")
    for k, t in state.items():
        ref = reference[k]
        if t.shape != ref.shape or t.dtype != ref.dtype or not torch.isfinite(t).all():
            raise ValueError(f"Invalid adapter tensor: {k}")


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def shuffled_order(n, *, seed, round_index, client, epochs):
    order = []
    for ep in range(epochs):
        part = list(range(n))
        random.Random(f"followup-v1:{seed}:{round_index}:{client}:{ep}").shuffle(part)
        order.extend(part)
    return order


def client_identity(protocol_sha, round_index, client, rows, initial, order):
    return {
        "protocol_sha": protocol_sha,
        "round": round_index,
        "client": client,
        "rows_sha": digest_json(rows),
        "start_adapter_sha": adapter_digest(initial),
        "order_sha": digest_json(order),
    }


def train_client(
    backend,
    rows,
    initial,
    cfg,
    *,
    protocol_sha,
    round_index,
    client,
    path,
    repo,
    stop_requested=lambda: False,
    after_update=None,
):
    """Backend supplies adapter(), inject(state), loss(row), model and optimizer.

    loss returns (objective_sum, normalization_mass[, actual_target_tokens]).
    Legacy CE normalizes by tokens; task-weighted SFT normalizes by images.
    Replaying at most checkpoint_every updates after a hard crash is intentional.
    Completed samples/tokens are taken from the atomic checkpoint, never a log.
    """
    path = Path(path)
    n = len(rows)
    if n == 0 or any(r.get("split") != "train" for r in rows):
        raise ValueError("Client training must contain only nonempty train rows")
    epochs, accum = cfg["local_epochs"], cfg["grad_accum"]
    order = shuffled_order(
        n, seed=cfg["seed"], round_index=round_index, client=client, epochs=epochs
    )
    identity = client_identity(protocol_sha, round_index, client, rows, initial, order)
    steps_per_epoch = math.ceil(n / accum)
    steps_per_round = steps_per_epoch * epochs
    opt = backend.optimizer
    backend.inject(initial)
    if adapter_digest(backend.adapter()) != identity["start_adapter_sha"]:
        raise ValueError("Global adapter was not injected exactly")
    cursor = steps = tokens = 0
    loss_sum = seconds = loss_mass = 0.0
    if path.exists():
        saved = read_checkpoint(path)
        if saved["identity"] != identity:
            raise ValueError("Client resume identity mismatch")
        check_adapter(saved["adapter"], initial)
        if saved["adapter_sha"] != adapter_digest(saved["adapter"]):
            raise ValueError("Client adapter checksum mismatch")
        if saved["status"] == "complete":
            expected_tokens = cfg.get("expected_tokens", {}).get(client)
            if (
                saved["cursor"] != len(order)
                or saved["steps"] != steps_per_round
                or (
                    expected_tokens is not None
                    and saved["supervised_tokens"] != expected_tokens * epochs
                )
            ):
                raise ValueError("Completed client accounting mismatch")
            return saved
        cursor, steps, tokens = saved["cursor"], saved["steps"], saved["supervised_tokens"]
        if not 0 <= cursor <= len(order) or (cursor % n) % accum != 0:
            raise ValueError("Invalid client checkpoint cursor")
        if steps != (cursor // n) * steps_per_epoch + math.ceil((cursor % n) / accum):
            raise ValueError("Invalid client checkpoint step")
        loss_sum, seconds = saved["loss_sum"], saved["train_seconds"]
        loss_mass = saved.get("loss_normalization_mass", tokens)
        backend.inject(saved["adapter"])
        opt.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
    else:
        seed = int(digest_json(identity)[:8], 16)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    opt.zero_grad(set_to_none=True)
    backend.model.train()
    started = time.perf_counter()

    def snapshot(status):
        adapter = backend.adapter()
        check_adapter(adapter, initial)
        result = {
            "schema": "followup-client/v1",
            "identity": identity,
            "status": status,
            "cursor": cursor,
            "steps": steps,
            "supervised_tokens": tokens,
            "loss_normalization_mass": loss_mass,
            "loss_sum": loss_sum,
            "train_seconds": seconds + time.perf_counter() - started,
            "adapter": adapter,
            "adapter_sha": adapter_digest(adapter),
        }
        if status != "complete":
            result.update(optimizer=opt.state_dict(), rng=rng_state())
        save_checkpoint(path, result, repo=repo)
        save_json(
            path.with_suffix(".json"),
            {k: v for k, v in result.items() if k not in ("adapter", "optimizer", "rng")},
            repo=repo,
        )
        return result

    while cursor < len(order):
        guard(repo)
        if stop_requested():
            snapshot("paused")
            raise InterruptedError("Stopped at optimizer boundary")
        # Flush at epoch boundaries, including the final partial accumulation.
        end = min(cursor + accum, (cursor // n + 1) * n)
        denominator = 0
        raw_tokens = 0
        for pos in range(cursor, end):
            loss_result = backend.loss(rows[order[pos]])
            ce, count = loss_result[:2]
            actual_tokens = loss_result[2] if len(loss_result) == 3 else count
            if count <= 0 or not torch.isfinite(ce):
                raise ValueError("Empty or nonfinite supervised loss")
            ce.backward()
            denominator += int(count)
            raw_tokens += int(actual_tokens)
            loss_sum += float(ce.detach())
        params = [p for p in backend.model.parameters() if p.requires_grad]
        rescale_grads_(params, denominator)
        if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            raise ValueError("Nonfinite gradient")
        lr = cosine_lr(
            cfg["learning_rate"],
            round_index * steps_per_round + steps,
            cfg["rounds"] * steps_per_round,
            lrf=cfg["lrf"],
        )
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        cursor = end
        steps += 1
        tokens += raw_tokens
        loss_mass += denominator
        if steps % cfg["checkpoint_every"] == 0 or cursor == len(order):
            snapshot("training")
            print(
                json.dumps(
                    {
                        "event": "train",
                        "round": round_index + 1,
                        "client": client,
                        "rows": cursor,
                        "total_rows": len(order),
                        "steps": steps,
                        "lr": lr,
                        "mean_objective": loss_sum / loss_mass,
                        "loss_normalization": cfg.get("loss_normalization", "token"),
                    }
                ),
                flush=True,
            )
        if after_update is not None:
            after_update(steps)
    expected = cfg.get("expected_tokens", {}).get(client)
    if expected is not None and tokens != expected * epochs:
        raise ValueError(f"Supervised token mismatch: {tokens} != {expected * epochs}")
    if cursor != len(order) or steps != steps_per_round:
        raise ValueError("Incomplete client accounting")
    if adapter_digest(backend.adapter()) == adapter_digest(initial):
        raise ValueError("Client did not update global adapter")
    return snapshot("complete")


def aggregate_clients(results, initial, *, clients, protocol_sha, round_index, weighting="tokens"):
    """All participants must finish from the same global state; use the declared weight unit."""
    from fl.aggregate import weighted_fedavg

    if list(results) != list(clients):
        raise ValueError("Missing, duplicate, or reordered clients")
    if weighting not in ("tokens", "examples"):
        raise ValueError("Unknown aggregation weighting")
    start_sha = adapter_digest(initial)
    keys = sorted(initial)
    arrays, counts, receipts = [], [], {}
    for client in clients:
        r = results[client]
        expected = {
            "protocol_sha": protocol_sha,
            "round": round_index,
            "client": client,
            "start_adapter_sha": start_sha,
        }
        if r["status"] != "complete" or any(r["identity"].get(k) != v for k, v in expected.items()):
            raise ValueError("Client is incomplete or started from a different global model")
        check_adapter(r["adapter"], initial)
        if r["adapter_sha"] != adapter_digest(r["adapter"]) or r["supervised_tokens"] <= 0:
            raise ValueError("Invalid client digest or aggregation weight")
        arrays.append([r["adapter"][k].numpy() for k in keys])
        counts.append(r["supervised_tokens"] if weighting == "tokens" else r["cursor"])
        receipts[client] = {
            k: r[k]
            for k in (
                "identity",
                "adapter_sha",
                "steps",
                "cursor",
                "supervised_tokens",
                "train_seconds",
            )
        }
    aggregated = weighted_fedavg(arrays, counts, keys, initial)
    state = {k: torch.from_numpy(v).to(initial[k].dtype) for k, v in zip(keys, aggregated.ndarrays)}
    return {
        "schema": "followup-global/v1",
        "protocol_sha": protocol_sha,
        "round": round_index + 1,
        "parent_sha": start_sha,
        "adapter": state,
        "adapter_sha": adapter_digest(state),
        "aggregation": ("supervised_token" if weighting == "tokens" else "example")
        + "_weighted_FedAvg_separate_LoRA_A_B",
        "clients": receipts,
        "weights": dict(zip(clients, counts)),
    }
