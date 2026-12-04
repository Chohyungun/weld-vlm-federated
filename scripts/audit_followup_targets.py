"""Count every corrected SFT target with the installed tokenizer; no GPU or images."""

import argparse
from pathlib import Path
import sys
import os
from collections import defaultdict
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer
from vlm.uni_config import load_uni_config
from vlm.pilot_vlm import build_target, load_prompt
from vlm.coords import ImageGeom, CoordCfg
from vlm.followup_supervision import input_prompt
from fl.followup import save_json, file_sha


def audit(folder):
    cfg = load_uni_config()
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id, revision=cfg.model_revision, local_files_only=True
    )
    prompt, _ = load_prompt(cfg.prompt_path)
    rows = []
    for name in ("pairs.jsonl", "test_pairs.jsonl"):
        with (folder / name).open(encoding="utf-8") as f:
            rows.extend(json.loads(l) for l in f)
    cache = {}
    counts = []
    for r in rows:
        text = input_prompt(prompt, r)
        if text not in cache:
            user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
            prefix = tokenizer.apply_chat_template(
                [user], tokenize=True, add_generation_prompt=True, **cfg.chat_template_kwargs
            )
            if hasattr(prefix, "keys"):
                prefix = prefix["input_ids"]
            cache[text] = (user, prefix)
        user, prefix = cache[text]
        target = build_target(
            r,
            ImageGeom(orig_w=r["width_px"], orig_h=r["height_px"]),
            CoordCfg(coord_space="ABS_ORIG"),
            recipe="json_line_then_basis",
        )
        full = tokenizer.apply_chat_template(
            [user, {"role": "assistant", "content": [{"type": "text", "text": target}]}],
            tokenize=True,
            **cfg.chat_template_kwargs,
        )
        if hasattr(full, "keys"):
            full = full["input_ids"]
        if full[: len(prefix)] != prefix:
            raise ValueError("Training/generation prefix mismatch")
        counts.append(
            {
                "image_id": r["image_id"],
                "client": r["client"],
                "split": r["split"],
                "tokens": len(full) - len(prefix),
            }
        )
    totals = defaultdict(int)
    maxima = {}
    for r in counts:
        if r["split"] == "train":
            totals[r["client"]] += r["tokens"]
            if r["client"] not in maxima or r["tokens"] > maxima[r["client"]]["tokens"]:
                maxima[r["client"]] = r
    result = {
        "pairs_sha256": file_sha(folder / "pairs.jsonl"),
        "expected_train_tokens": dict(totals),
        "max_train_rows": maxima,
        "max_all_target_tokens": max(r["tokens"] for r in counts),
        "n_rows": len(counts),
        "target_lengths_only_not_generation_quality": True,
        "includes_test_for_output_budget_only": True,
        "model_revision": cfg.model_revision,
        "script_sha256": file_sha(__file__),
    }
    save_json(folder / "TOKEN_AUDIT.json", result, repo=ROOT)
    save_json(folder / "target_lengths.json", counts, repo=ROOT)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, type=Path)
    audit(p.parse_args().dataset)
