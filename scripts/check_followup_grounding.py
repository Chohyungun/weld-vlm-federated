"""Local controlled box-occlusion diagnostic. Does not claim causal faithfulness or correctness."""

import argparse
from pathlib import Path
import json
import sys
import time
from PIL import Image, ImageStat, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.followup_federated import load_protocol, read_global, groups_for
from vlm.followup_runtime import QwenBackend
from fl.followup import save_json, file_sha, guard
from inspection.evidence import prediction_evidence, matching_prediction, control_box


def run(run_dir, round_number, ids, max_boxes=3):
    guard(ROOT)
    protocol = load_protocol(run_dir)
    state = read_global(run_dir, protocol, round_number)
    _, rows = groups_for(protocol)
    lookup = {r["image_id"]: r for r in rows}
    if not set(ids) <= set(lookup):
        raise ValueError("Only development validation IDs are allowed")
    backend = QwenBackend(protocol["config"])
    backend.inject(state["adapter"])
    records = []
    for iid in ids:
        row = lookup[iid]
        with Image.open(row["image_path"]) as source:
            original = source.convert("RGB")
        base = backend.generate(row)
        evidence = prediction_evidence(base["text"], row, ROOT / "corpus/rules/limits_v2_pilot.csv")
        checks = []
        fill = tuple(int(v) for v in ImageStat.Stat(original).mean)
        for pred in evidence["boxes"][:max_boxes]:
            box = list(map(int, pred["bbox"]))
            control = control_box(box, *original.size)
            if control is None:
                checks.append({"box": pred, "status": "no_nonoverlapping_equal_area_control"})
                continue
            responses = {}
            for name, region in [("predicted_region", box), ("control_region", control)]:
                image = original.copy()
                ImageDraw.Draw(image).rectangle(
                    (region[0], region[1], region[2] - 1, region[3] - 1), fill=fill
                )
                responses[name] = backend.generate(row, image_override=image)
            checks.append(
                {
                    "box": pred,
                    "control_box": control,
                    "responses": responses,
                    "retained_after_predicted_region_mask": matching_prediction(
                        responses["predicted_region"]["text"], pred["code"], box
                    ),
                    "retained_after_control_region_mask": matching_prediction(
                        responses["control_region"]["text"], pred["code"], box
                    ),
                }
            )
        records.append(
            {
                "image_id": iid,
                "input_sha256": file_sha(row["image_path"]),
                "baseline": base,
                "checks": checks,
                "status": "tested" if checks else "no_valid_predicted_boxes_not_a_pass",
            }
        )
    result = {
        "protocol_sha": protocol["sha256"],
        "adapter_sha": state["adapter_sha"],
        "round": round_number,
        "method": "equal-area uniform-mask intervention on predicted and nonoverlapping control region; deterministic regeneration",
        "records": records,
        "expert_reviewed": False,
        "limitations": [
            "Masking changes the image distribution.",
            "Loss of a predicted box measures intervention response, not whether the original detection was correct.",
            "Small diagnostic sample; not a user study or calibrated confidence measure.",
        ],
        "script_sha256": file_sha(__file__),
    }
    path = run_dir / "grounding" / f"round_{round_number:02d}_{time.time_ns()}.json"
    save_json(path, result, repo=ROOT)
    print(json.dumps({"report": str(path), "images": len(records)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--image-id", action="append", required=True)
    a = p.parse_args()
    run(a.run, a.round, a.image_id)
