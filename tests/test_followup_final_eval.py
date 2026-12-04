import json
import pytest
from fl.followup import file_sha
from scripts.followup_federated import final_evaluation_context
from vlm.followup_runtime import validation_scores


def test_final_test_is_full_predeclared_partition_and_rejects_tampering(tmp_path):
    path = tmp_path / "test.jsonl"
    row = {"image_id": "test-only", "split": "eval", "client": "C3"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    selected = [{"image_id": "test-only", "stratum": "C3", "sample": 1, "population": 1}]
    p = {
        "sha256": "fixed",
        "config": {"rounds": 10, "validation": {}},
        "validation_selection": [{"image_id": "val-only"}],
        "final_evaluation": {
            "path": str(path),
            "sha256": file_sha(path),
            "selection": selected,
            "round": 10,
        },
    }
    rows, context = final_evaluation_context(p)
    assert (
        rows == [row]
        and context["validation_selection"] == selected
        and context["sha256"] == "fixed"
    )
    assert p["validation_selection"] == [{"image_id": "val-only"}]
    assert "previously exposed" in context["config"]["validation"]["evaluation_role"]
    p["final_evaluation"]["round"] = 9
    with pytest.raises(ValueError, match="scope"):
        final_evaluation_context(p)
    p["final_evaluation"]["round"] = 10
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        final_evaluation_context(p)


def test_normal_false_positive_and_failure_rates_are_separate():
    rows = [
        {"image_id": i, "client": "C1", "skeleton": {"defects": []}}
        for i in ("fp", "failed", "normal")
    ]
    gens = [
        {
            "image_id": "fp",
            "text": '{"defects":[{"iso_code":"100","bbox_2d":[0,0,10,10]}]}',
            "stop": "eos",
        },
        {"image_id": "failed", "text": "not JSON", "stop": "length_or_other"},
        {"image_id": "normal", "text": '{"defects":[]}', "stop": "eos"},
    ]
    selected = [
        {"image_id": i, "population": n, "sample": 1}
        for i, n in [("fp", 2), ("failed", 1), ("normal", 7)]
    ]
    result = validation_scores(rows, gens, selected, ["100"])
    assert result["image_level"]["normal_false_positive_image_rate"] == 0.2
    assert result["image_level"]["normal_failed_response_rate"] == 0.1
    assert result["image_level"]["normal_images_sample"] == 3


def test_recall_counts_missed_defects_without_inflation_from_normals():
    rows = [
        {
            "image_id": "defect",
            "client": "C1",
            "skeleton": {
                "defects": [
                    {"type": "100", "bbox_px": [0, 0, 10, 10]},
                    {"type": "100", "bbox_px": [20, 20, 30, 30]},
                ]
            },
        },
        {"image_id": "normal", "client": "C1", "skeleton": {"defects": []}},
    ]
    gens = [
        {
            "image_id": "defect",
            "text": '{"defects":[{"iso_code":"100","bbox_2d":[0,0,10,10]}]}',
            "stop": "eos",
        },
        {"image_id": "normal", "text": '{"defects":[]}', "stop": "eos"},
    ]
    selected = [{"image_id": r["image_id"], "population": 1, "sample": 1} for r in rows]
    result = validation_scores(rows, gens, selected, ["100", "301"])["primary_detection_metrics"][
        "unweighted_observed_sample"
    ]
    assert result["100"]["recall"] == 0.5 and result["100"]["fn"] == 1
    assert result["100"]["precision"] == 1 and result["100"]["f1"] == pytest.approx(2 / 3)
    assert result["301"]["recall"] is None and not result["301"]["assessable_recall"]
