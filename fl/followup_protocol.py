"""Create and verify the data, code and package bindings for a run."""

from __future__ import annotations
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
from fl.followup import digest_json, file_sha, save_json

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
CLIENTS = ("C1", "C2", "C3")


def versions():
    return {k: importlib.metadata.version(k) for k in PACKAGES}


def source_hashes():
    files = [
        Path("scripts/followup_federated.py"),
        Path("configs/base.yaml"),
        Path("data/followup_dataset.py"),
        Path("data/followup_partition.py"),
    ]
    for name in ("vlm", "fl", "detection", "evaluation", "followup_core"):
        files.extend(sorted(Path(name).rglob("*.py")))
    return {p.as_posix(): file_sha(p) for p in files}


def all_pairs(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def groups_for(protocol):
    rows = all_pairs(protocol["config"]["pairs_path"])
    if file_sha(protocol["config"]["pairs_path"]) != protocol["pairs_sha256"]:
        raise ValueError("Pairs file changed")
    groups = {}
    for client, ids in protocol["train_ids"].items():
        wanted = set(ids)
        matching = [
            r
            for r in rows
            if r["split"] == "train" and r["client"] == client and r["image_id"] in wanted
        ]
        by_id = {r["image_id"]: r for r in matching}
        if len(matching) != len(ids) or set(by_id) != wanted:
            raise ValueError("Training row identity/order changed")
        group = [by_id[i] for i in ids]
        groups[client] = group
    return groups, [r for r in rows if r["split"] == "val"]


def prepare(run, smoke=False, dataset=None):
    from vlm.uni_config import load_uni_config
    from vlm.pilot_vlm import load_prompt
    from vlm.followup_runtime import select_validation

    if (run / "protocol.json").exists():
        raise ValueError("Protocol already exists; resume it rather than overwriting")
    print(json.dumps({"event": "preparing", "stage": "configuration"}), flush=True)
    old = load_uni_config()
    if old.coord_space != "ABS_ORIG":
        raise ValueError("This follow-up scorer requires ABS_ORIG coordinates")
    data_receipt = None
    pairs_path = old.pairs_path
    if dataset is not None:
        dataset = Path(dataset)
        data_receipt = json.loads((dataset / "READY.json").read_text(encoding="utf-8"))
        pairs_path = (dataset / "pairs.jsonl").as_posix()
        if file_sha(pairs_path) != data_receipt["pairs_sha256"]:
            raise ValueError("Corrected data receipt mismatch")
        release = json.loads((dataset / "RELEASE_CHECK.json").read_text(encoding="utf-8"))
        if not release.get("passed") or release["pairs_sha256"] != data_receipt["pairs_sha256"]:
            raise ValueError("Independent corrected data check required")
        source_receipts = {r["image_id"]: r for r in all_pairs(dataset / "source_receipts.jsonl")}
        if file_sha(dataset / "source_receipts.jsonl") != data_receipt["source_receipts_sha256"]:
            raise ValueError("Source receipt mismatch")
    rows = all_pairs(pairs_path)
    groups = {c: [r for r in rows if r["split"] == "train" and r["client"] == c] for c in CLIENTS}
    if smoke:
        # The smoke run is explicitly separate and can never be reported as full-data training.
        for client in CLIENTS:
            groups[client] = sorted(
                groups[client], key=lambda r: digest_json(["followup-smoke", r["image_id"]])
            )[:8]
    elif dataset is None and {c: len(v) for c, v in groups.items()} != {
        "C1": 23806,
        "C2": 14629,
        "C3": 6410,
    }:
        raise ValueError("Full-training population changed; audit before making a new protocol")
    cfg = {
        "rounds": 2 if smoke else 10,
        "local_epochs": 1,
        "train_fraction": None if smoke else 1.0,
        "micro_batch": 1,
        "grad_accum": 8,
        "learning_rate": 1e-4,
        "lrf": 0.01,
        "optimizer": "AdamW",
        "optimizer_reset_each_round": True,
        "seed": old.seeds[0],
        "checkpoint_every": 1 if smoke else 50,
        "model_id": old.model_id,
        "model_revision": old.model_revision,
        "pairs_path": pairs_path,
        "prompt_path": old.prompt_path,
        "prompt_text_sha": load_prompt(old.prompt_path)[1],
        "processor_kwargs": old.processor_kwargs,
        "chat_template_kwargs": old.chat_template_kwargs,
        "coord_space": old.coord_space,
        "recipe": "json_line_then_basis",
        "expected_tokens": {} if smoke or dataset is not None else old.expected_supervised_tokens,
        "classes": ["100", "2011", "301", "401"],
        "metric_priority": ["per_class_recall", "per_class_f1", "missed_defect_count_FN"],
        "metric_companions": [
            "precision",
            "normal_image_false_positive_rate",
            "parse_failure_rate",
            "class_support",
        ],
        "deployment_acceptance_thresholds": None,
        "validation": {
            "split": "val",
            "per_client_defect_normal_stratum": 1 if smoke else 16,
            "max_new_tokens": 64 if smoke else 1280,
            "selection": "fixed_seedless_sha256_rank_followup-val-v1",
            "rounds": "initial_and_every_global_round",
            "early_stopping": False,
            "select_best_checkpoint": False,
        },
    }
    val = select_validation([r for r in rows if r["split"] == "val"], 1 if smoke else 16)
    if dataset is not None:
        from data.followup_dataset import select_validation_coverage

        cfg.update(
            metadata_input=True,
            loss_normalization="image_task_weighted",
            json_loss_weight=0.75,
            aggregation_weighting="examples",
            class_weight_source="train_only_inverse_sqrt_capped4_mean1",
        )
        cfg["validation"].update(
            max_new_tokens=128 if smoke else 2560,
            selection="fixed_exact_class_set_x_client_sha256_strata",
            known_dependence="Repartition of previously exposed data; source groups and verified near edges kept together; residual large-shift similarity unverified",
        )
        val = select_validation_coverage(
            [r for r in rows if r["split"] == "val"], 1 if smoke else 16
        )
        if smoke:
            val = val[:6]
        token_audit_path = dataset / "TOKEN_AUDIT.json"
        if not smoke:
            if not token_audit_path.exists():
                raise ValueError("Corrected dataset token audit required")
            token_audit = json.loads(token_audit_path.read_text(encoding="utf-8"))
            if token_audit["pairs_sha256"] != data_receipt["pairs_sha256"]:
                raise ValueError("Token audit identity mismatch")
            cfg["expected_tokens"] = token_audit["expected_train_tokens"]
            cfg["validation"]["max_new_tokens"] = max(
                2560, token_audit["max_all_target_tokens"] + 64
            )
    final_evaluation = None
    if dataset is not None and not smoke:
        test_path = dataset / "test_pairs.jsonl"
        test_rows = all_pairs(test_path)
        if file_sha(test_path) != data_receipt["test_pairs_sha256"] or any(
            r["split"] != "eval" for r in test_rows
        ):
            raise ValueError("Final evaluation data identity/split mismatch")
        if {r["image_id"] for r in rows} & {r["image_id"] for r in test_rows}:
            raise ValueError("Test contamination")
        final_evaluation = {
            "path": test_path.as_posix(),
            "sha256": file_sha(test_path),
            "selection": [
                {"image_id": r["image_id"], "stratum": r["client"], "population": 1, "sample": 1}
                for r in test_rows
            ],
            "round": cfg["rounds"],
            "all_test_rows": True,
            "model_selection": False,
        }
    else:
        test_rows = []
    used_ids = (
        {r["image_id"] for rs in groups.values() for r in rs}
        | {v["image_id"] for v in val}
        | {r["image_id"] for r in test_rows}
    )
    print(
        json.dumps({"event": "preparing", "stage": "image_hashes", "images": len(used_ids)}),
        flush=True,
    )
    manifest = []
    for row in rows + test_rows:
        if row["image_id"] in used_ids:
            p = Path(row["image_path"])
            image_sha = file_sha(p)
            if (
                dataset is not None
                and image_sha != source_receipts[row["image_id"]]["input_sha256"]
            ):
                raise ValueError("Input no longer matches original reproduction receipt")
            manifest.append(
                {
                    "image_id": row["image_id"],
                    "path": p.as_posix(),
                    "bytes": p.stat().st_size,
                    "sha256": image_sha,
                }
            )
    if len(manifest) != len(used_ids):
        raise ValueError("Duplicate image identifiers")
    print(json.dumps({"event": "preparing", "stage": "source_hashes"}), flush=True)
    protocol = {
        "schema": "weld-vlm-followup/v1",
        "config": cfg,
        "purpose": "actual_gpu_smoke_not_research_result"
        if smoke
        else (
            "full_data_R10_corrected_dataset"
            if dataset
            else "full_data_R10_existing_split_extension"
        ),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "user_decision": "2026-12-03: full training data and global redistribution through 10 rounds",
        "train_ids": {c: [r["image_id"] for r in rs] for c, rs in groups.items()},
        "validation_selection": val,
        "image_manifest": manifest,
        "pairs_sha256": file_sha(pairs_path),
        "source_hashes": source_hashes(),
        "versions": versions(),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "aggregation": ("example" if dataset else "supervised_token")
        + "_weighted_FedAvg_separate_LoRA_A_B",
        "topology": "sequential_clients_on_one_device_simulation_no_actual_network",
        "checkpoint_retention": "all client final adapters, all global rounds, one active optimizer per client",
        "research_limits": [
            "Single seed; multi-seed replication remains required",
            "Existing split/preprocessing and known near-duplicates are not independent confirmation",
            "R10 E1 does not replace matched-compute controls or all Appendix follow-up experiments",
            "Validation curve is developmental; final test is separate",
            "Expert review unavailable by user decision; automatic checks are not domain validation",
        ],
        "code_and_input_freeze": "Local immutable protocol before new training; not an externally timestamped preregistration",
    }
    if dataset is not None:
        protocol["data_receipt"] = {
            "path": (dataset / "READY.json").as_posix(),
            "sha256": file_sha(dataset / "READY.json"),
            "report": data_receipt,
            "release_check_sha256": file_sha(dataset / "RELEASE_CHECK.json"),
        }
        protocol["research_limits"][1] = (
            "New development partition of previously exposed data; large-shift duplicate search and external validation incomplete"
        )
    if final_evaluation is not None:
        protocol["final_evaluation"] = final_evaluation
    protocol["sha256"] = digest_json(protocol)
    save_json(run / "protocol.json", protocol, repo=ROOT)
    print(
        json.dumps(
            {
                "event": "prepared",
                "run": str(run),
                "protocol_sha": protocol["sha256"],
                "rounds": cfg["rounds"],
                "train_counts": {c: len(rs) for c, rs in groups.items()},
                "validation_count": len(val),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def load_protocol(run, *, check_images=False):
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in protocol.items() if k != "sha256"}
    if digest_json(body) != protocol["sha256"]:
        raise ValueError("Protocol was modified")
    if source_hashes() != protocol["source_hashes"]:
        raise ValueError("Training/evaluation source changed after protocol creation")
    if versions() != protocol["versions"]:
        raise ValueError("Package versions changed; do not silently resume a different runtime")
    if check_images:
        for image in protocol["image_manifest"]:
            if file_sha(image["path"]) != image["sha256"]:
                raise ValueError(f"Image content changed: {image['image_id']}")
    return protocol


def final_evaluation_context(protocol):
    spec = protocol["final_evaluation"]
    if file_sha(spec["path"]) != spec["sha256"]:
        raise ValueError("Final test file changed")
    rows = all_pairs(spec["path"])
    expected = {v["image_id"] for v in spec["selection"]}
    if (
        len(rows) != len(expected)
        or {r["image_id"] for r in rows} != expected
        or any(r["split"] != "eval" for r in rows)
        or spec["round"] != protocol["config"]["rounds"]
    ):
        raise ValueError("Final test scope mismatch")
    config = {
        **protocol["config"],
        "validation": {
            **protocol["config"]["validation"],
            "evaluation_role": "Full final development-test partition at predeclared last round; previously exposed source data, not external validation.",
        },
    }
    return rows, {**protocol, "config": config, "validation_selection": spec["selection"]}
