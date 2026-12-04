"""Checkpoint integrity, identity, and resume-state validation."""

from __future__ import annotations

import math
from pathlib import Path
import zipfile

from followup_ops.files import digest


class ValidationDeferred(RuntimeError):
    """Retry validation when memory or execution time is available."""


def transport_check(path, expected):
    """Check size, SHA256 and ZIP CRC without loading tensors."""
    if Path(path).stat().st_size != expected["size"] or digest(path) != expected["sha256"]:
        raise ValueError("Backup readback hash/size mismatch")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError("Backup ZIP CRC mismatch: " + bad)


def inspect_checkpoint(path, protocol, relative, *, run=None, expectations=None):
    """Validate this run's trusted local checkpoint in a CPU subprocess."""
    import torch

    torch.set_num_threads(1)
    from fl.followup import adapter_digest, check_adapter, digest_json, shuffled_order

    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError("Checkpoint ZIP CRC mismatch: " + bad)
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if adapter_digest(saved["adapter"]) != saved["adapter_sha"]:
        raise ValueError("Adapter checksum mismatch")
    if not all(torch.isfinite(t).all() for t in saved["adapter"].values()):
        raise ValueError("Nonfinite adapter")
    relative = Path(relative)
    if relative.parts[0] == "global":
        number = int(relative.stem.split("_")[1])
        if saved["protocol_sha"] != protocol["sha256"] or saved["round"] != number:
            raise ValueError("Global identity mismatch")
    else:
        number = int(relative.parts[0].split("_")[1]) - 1
        client = relative.stem
        identity = saved["identity"]
        if (
            identity["protocol_sha"] != protocol["sha256"]
            or identity["round"] != number
            or identity["client"] != client
        ):
            raise ValueError("Client identity mismatch")
        cfg = protocol["config"]
        n, accum, epochs = (
            len(protocol["train_ids"][client]),
            cfg["grad_accum"],
            cfg["local_epochs"],
        )
        total, steps_per_epoch = n * epochs, math.ceil(n / accum)
        cursor, steps = saved["cursor"], saved["steps"]
        if saved["status"] not in ("training", "paused", "complete"):
            raise ValueError("Unknown checkpoint status")
        if not isinstance(cursor, int) or not 0 <= cursor <= total:
            raise ValueError("Invalid cursor")
        if saved["status"] == "complete":
            if cursor != total or steps != steps_per_epoch * epochs:
                raise ValueError("Completed checkpoint accounting mismatch")
            expected_tokens = cfg.get("expected_tokens", {}).get(client)
            if (
                expected_tokens is not None
                and saved["supervised_tokens"] != expected_tokens * epochs
            ):
                raise ValueError("Completed checkpoint token mismatch")
        else:
            if (cursor % n) % accum or steps != (cursor // n) * steps_per_epoch + math.ceil(
                (cursor % n) / accum
            ):
                raise ValueError("Partial checkpoint boundary mismatch")
            if not all(k in saved for k in ("optimizer", "rng")):
                raise ValueError("Incomplete checkpoint lacks optimizer or RNG")
            opt, rng = saved["optimizer"], saved["rng"]
            if not opt.get("param_groups") or "state" not in opt or (steps and not opt["state"]):
                raise ValueError("Optimizer state missing")
            for entry in opt["state"].values():
                if not all(key in entry for key in ("step", "exp_avg", "exp_avg_sq")):
                    raise ValueError("AdamW state incomplete")
                for value in entry.values():
                    if torch.is_tensor(value) and not torch.isfinite(value).all():
                        raise ValueError("Optimizer contains nonfinite values")
            if set(rng) != {"python", "numpy", "torch", "cuda"}:
                raise ValueError("RNG state incomplete")
            if rng["torch"].dtype != torch.uint8 or rng["torch"].ndim != 1:
                raise ValueError("Torch RNG malformed")
        order = shuffled_order(
            n, seed=cfg["seed"], round_index=number, client=client, epochs=epochs
        )
        if identity["order_sha"] != digest_json(order):
            raise ValueError("Training order mismatch")
        if expectations is not None:
            if (
                expectations["protocol_sha"] != protocol["sha256"]
                or identity["rows_sha"] != expectations["rows_sha"][client]
            ):
                raise ValueError("Training rows mismatch")
        if run is not None:
            parent = torch.load(
                Path(run) / "global" / f"round_{number:02d}.pt",
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
            if (
                parent["protocol_sha"] != protocol["sha256"]
                or parent["round"] != number
                or parent["adapter_sha"] != adapter_digest(parent["adapter"])
                or parent["adapter_sha"] != identity["start_adapter_sha"]
            ):
                raise ValueError("Parent global binding mismatch")
            check_adapter(saved["adapter"], parent["adapter"])
    return {k: v for k, v in saved.items() if k not in ("adapter", "optimizer", "rng")}
