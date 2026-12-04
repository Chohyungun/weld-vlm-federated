"""Explain saved predictions locally after the training GPU is free; never train or upload."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _thread_option in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_option] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from followup_xai.gradcam import (
    append_response,
    assert_no_active_training,
    digest,
    gradient_map,
    prediction_target,
    target_token_indices,
)


def run(run_dir, number, image_ids, indices, dry_run=False, *, queue=None):
    os.chdir(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
    )
    run_dir = run_dir.resolve()
    if not run_dir.is_relative_to(ROOT / "outputs/followup_u"):
        raise ValueError("Use a local named follow-up run")
    if not dry_run:
        assert_no_active_training(ROOT / "outputs/followup_u")
    from scripts.followup_federated import load_protocol, read_global, groups_for
    from vlm.followup_runtime import QwenBackend, read_validation_cache, validation_binding
    from fl.followup import guard, file_sha, save_json, adapter_digest, run_lock
    from vlm.followup_supervision import input_prompt
    from PIL import Image

    protocol = load_protocol(run_dir)
    if queue is not None:
        from inspection.server import Store
        from inspection.xai_queue import verify_queue, require_completed_training

        store = Store(ROOT / Path(protocol["config"]["pairs_path"]).parent, run_dir)
        queued_tasks = verify_queue(queue, store)
        if not dry_run:
            require_completed_training(store)
        image_ids = [task["image_id"] for task in queued_tasks]
        if not queued_tasks:
            raise ValueError("No supported explanation targets in this queue")
    state = read_global(run_dir, protocol, number)
    binding = validation_binding(protocol, state)
    selected = {row["image_id"] for row in protocol["validation_selection"]}
    folder = run_dir / "validation" / f"round_{number:02d}"
    if not read_validation_cache(folder, binding, selected):
        raise ValueError("Only a complete, verified development-validation round can be explained")
    if not set(image_ids) <= selected:
        raise ValueError("Only development-validation predictions are allowed")
    _, rows = groups_for(protocol)
    rows = {r["image_id"]: r for r in rows}
    manifest = {r["image_id"]: r["sha256"] for r in protocol["image_manifest"]}
    generations = {
        r["generation"]["image_id"]: r["generation"]
        for r in (
            json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("generation_*.json")
        )
    }
    requests = []
    combinations = (
        [(task["image_id"], task["target"]["defect_index"], task) for task in queued_tasks]
        if queue is not None
        else [(iid, index, None) for iid in image_ids for index in indices]
    )
    for iid, index, task in combinations:
        row, gen = rows[iid], generations[iid]
        if file_sha(row["image_path"]) != manifest[iid]:
            raise ValueError("Explanation image differs from saved model input")
        target, span = prediction_target(gen["text"], index, row["width_px"], row["height_px"])
        if task is not None and (
            task["target"] != target
            or task["row_sha256"] != digest(row)
            or task["prediction_text_sha256"] != hashlib.sha256(gen["text"].encode()).hexdigest()
            or task["input_sha256"] != manifest[iid]
            or queue["binding"] != binding
        ):
            raise ValueError("Queue target or model/row/response binding changed")
        requests.append((row, gen, target, span))
    if dry_run:
        return {
            "status": "input_contract_checked_no_gradcam_generated",
            "binding": binding,
            "targets": [{"image_id": r["image_id"], "target": t} for r, g, t, s in requests],
        }
    with run_lock(run_dir, repo=ROOT):
        guard(ROOT)
        assert_no_active_training(ROOT / "outputs/followup_u")
        if queue is not None:
            require_completed_training(store)
        backend = QwenBackend(protocol["config"])
        backend.inject(state["adapter"])
        backend.model.gradient_checkpointing_disable()
        records = []
        for row, gen, target, span in requests:
            guard(ROOT)
            encoded = backend.proc.tokenizer(
                gen["text"], add_special_tokens=False, return_offsets_mapping=True
            )
            tokens = target_token_indices(
                encoded["offset_mapping"],
                span,
                allow_shared_punctuation=target["defect_index"] is None,
            )
            response_ids = encoded["input_ids"][: max(tokens) + 1]
            with Image.open(row["image_path"]) as source:
                img = source.convert("RGB")
            prompt = input_prompt(
                backend.prompt, row, protocol["config"].get("metadata_input", False)
            )
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}],
                }
            ]
            enc = backend.proc.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                **protocol["config"]["chat_template_kwargs"],
            )
            enc = {k: v.to(backend.device) if hasattr(v, "to") else v for k, v in enc.items()}
            enc, prefix = append_response(enc, response_ids)
            result = gradient_map(
                backend.model,
                enc,
                [prefix + i - 1 for i in tokens],
                [encoded["input_ids"][i] for i in tokens],
            )
            records.append(
                {
                    "image_id": row["image_id"],
                    "input_sha256": manifest[row["image_id"]],
                    "row_sha256": digest(row),
                    "prediction_text_sha256": hashlib.sha256(gen["text"].encode()).hexdigest(),
                    "target": target,
                    "target_token_indices": tokens,
                    "objective_character_span": list(span),
                    "objective_token_offsets": [encoded["offset_mapping"][i] for i in tokens],
                    "objective_token_text": gen["text"][
                        encoded["offset_mapping"][tokens[0]][0] : encoded["offset_mapping"][
                            tokens[-1]
                        ][1]
                    ],
                    "shared_boundary_punctuation": any(
                        encoded["offset_mapping"][i][0] < span[0]
                        or encoded["offset_mapping"][i][1] > span[1]
                        for i in tokens
                    ),
                    **result,
                }
            )
        if adapter_digest(backend.adapter()) != state["adapter_sha"]:
            raise ValueError("Explanation changed the saved model parameters")
        report = {
            "schema": "followup-gradcam/v1",
            "method": "gradcam",
            "binding": binding,
            "actual_model_gradients": True,
            "expert_reviewed": False,
            "records": records,
            "limitations": [
                "Teacher-forced probabilities of re-tokenized saved decoded response; not recorded generation probabilities.",
                "Explains the selected defect-code occurrence, not bbox-coordinate confidence or correctness.",
                "An empty-list target explains the generated empty defects list, not evidence of safety; shared punctuation tokens are recorded explicitly.",
                "Normalized Grad-CAM intensity is neither calibrated confidence nor causal evidence.",
                "Frozen-model visual features are differentiated; no model update or expert evaluation is performed.",
            ],
            "script_sha256": file_sha(__file__),
            "engine_sha256": file_sha(ROOT / "followup_xai/gradcam.py"),
        }
        if queue is not None:
            report["queue_sha256"] = queue["queue_sha256"]
        report["report_sha256"] = digest(report)
        path = run_dir / "gradcam" / f"round_{number:02d}_{time.time_ns()}.json"
        save_json(path, report, repo=ROOT)
        return {"status": "generated", "report": str(path), "records": len(records)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--round", default="final")
    p.add_argument("--image-id", action="append")
    p.add_argument("--defect-index", action="append", type=int, default=None)
    p.add_argument("--empty-defects", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--prepare-queue", type=Path, help="CPU-only private case selection; writes no heatmap"
    )
    modes.add_argument(
        "--execute-queue",
        type=Path,
        help="After full run completion only; verifies every queued identity",
    )
    p.add_argument("--max-cases", type=int, default=18)
    p.add_argument("--per-bucket", type=int, default=1)
    p.add_argument("--targets-per-case", type=int, default=2)
    a = p.parse_args()
    if a.empty_defects and a.defect_index is not None:
        p.error("Choose empty-list or indexed defect targets")
    if a.prepare_queue or a.execute_queue:
        if a.image_id or a.defect_index or a.empty_defects:
            p.error("Queue mode determines targets from saved predictions")
        from inspection.server import Store
        from inspection.xai_queue import prepare_queue

        protocol = json.loads((a.run / "protocol.json").read_text(encoding="utf-8"))
        store = Store(ROOT / Path(protocol["config"]["pairs_path"]).parent, a.run)
        if a.prepare_queue:
            from fl.followup import save_json

            output = a.prepare_queue.resolve()
            if not output.is_relative_to(ROOT / "_workspace"):
                raise ValueError("Private case queues must stay under _workspace")
            number = a.round if a.round in ("latest", "final") else int(a.round)
            queue = prepare_queue(
                store,
                number,
                per_bucket=a.per_bucket,
                max_cases=a.max_cases,
                targets_per_case=a.targets_per_case,
            )
            save_json(output, queue, repo=ROOT)
            result = {
                "status": queue["status"],
                "queue": str(output),
                "round": queue["requested_round"],
                "cases": len(queue["cases"]),
                "targets": len(queue["tasks"]),
                "gpu_used": False,
            }
        else:
            queue = json.loads(a.execute_queue.read_text(encoding="utf-8"))
            result = run(a.run, queue["requested_round"], [], [], a.dry_run, queue=queue)
    else:
        if not a.image_id:
            p.error("--image-id or a queue mode is required")
        if a.round in ("latest", "final"):
            p.error("Single-case execution needs an explicit numeric --round")
        result = run(
            a.run,
            int(a.round),
            a.image_id,
            [None] if a.empty_defects else a.defect_index or [0],
            a.dry_run,
        )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
