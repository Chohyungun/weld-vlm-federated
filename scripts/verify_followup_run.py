"""Independently recalculate saved aggregation tensors and raw-token/row accounting."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from fl.followup import adapter_digest, read_checkpoint, save_json
from scripts.followup_federated import load_protocol
from vlm.followup_runtime import read_validation_cache, validation_binding


def verify(run):
    torch.set_num_threads(1)
    p = load_protocol(run)
    cfg = p["config"]
    folder = Path(cfg["pairs_path"]).parent
    lengths = {
        r["image_id"]: r["tokens"]
        for r in json.loads((folder / "target_lengths.json").read_text(encoding="utf-8"))
    }
    previous = read_checkpoint(run / "global/round_00.pt")
    rounds = []
    selected = {r["image_id"] for r in p["validation_selection"]}
    assert read_validation_cache(
        run / "validation/round_00", validation_binding(p, previous), selected
    )
    for number in range(1, cfg["rounds"] + 1):
        clients = {
            c: read_checkpoint(run / f"round_{number:02d}" / f"{c}.pt") for c in p["train_ids"]
        }
        global_state = read_checkpoint(run / f"global/round_{number:02d}.pt")
        expected_tokens = {
            c: sum(lengths[i] for i in ids) * cfg["local_epochs"]
            for c, ids in p["train_ids"].items()
        }
        exposures = {c: len(ids) * cfg["local_epochs"] for c, ids in p["train_ids"].items()}
        for c, r in clients.items():
            assert r["status"] == "complete" and r["cursor"] == exposures[c]
            assert r["supervised_tokens"] == expected_tokens[c]
            assert r["loss_normalization_mass"] == exposures[c]
            assert r["identity"]["start_adapter_sha"] == previous["adapter_sha"]
            assert (
                r["identity"]["protocol_sha"] == p["sha256"]
                and r["identity"]["round"] == number - 1
            )
            assert r["adapter_sha"] == adapter_digest(r["adapter"])
        assert global_state["weights"] == exposures
        maximum = 0.0
        for key, actual in global_state["adapter"].items():
            independent = torch.zeros_like(actual, dtype=torch.float64)
            for c, r in clients.items():
                independent += r["adapter"][key].double() * (exposures[c] / sum(exposures.values()))
            maximum = max(maximum, float((independent.to(actual.dtype) - actual).abs().max()))
            torch.testing.assert_close(independent.to(actual.dtype), actual, rtol=0, atol=0)
        assert global_state["adapter_sha"] == adapter_digest(global_state["adapter"])
        assert global_state["parent_sha"] == previous["adapter_sha"] != global_state["adapter_sha"]
        score = read_validation_cache(
            run / f"validation/round_{number:02d}", validation_binding(p, global_state), selected
        )
        assert score and "primary_detection_metrics" in score
        rounds.append(
            {
                "round": number,
                "all_clients_received_previous_global": True,
                "exposures": exposures,
                "supervised_tokens": expected_tokens,
                "independent_aggregation_max_abs_difference": maximum,
                "client_train_seconds": {c: r["train_seconds"] for c, r in clients.items()},
                "global_sha": global_state["adapter_sha"],
                "parent_sha": global_state["parent_sha"],
            }
        )
        previous = global_state
    result = {
        "passed": True,
        "purpose": p["purpose"],
        "protocol_sha": p["sha256"],
        "rounds": rounds,
        "unique_training_images": sum(map(len, p["train_ids"].values())),
        "validation_images": len(selected),
        "performance_claim": False,
    }
    save_json(run / "INDEPENDENT_VERIFICATION.json", result, repo=ROOT)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    verify(p.parse_args().run)
