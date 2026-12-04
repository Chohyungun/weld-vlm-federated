import numpy as np
import pytest
from data.followup_dataset import (
    Components,
    exact_duplicate_policy,
    assign_group_splits,
    class_image_weights,
    select_validation_coverage,
    location_summary,
    strict_near,
)


def row(i, code=None, split="train", client="C1"):
    return {
        "image_id": str(i),
        "split": split,
        "client": client,
        "material": "ST",
        "width_px": 1280,
        "height_px": 720,
        "skeleton": {
            "defects": [] if code is None else [{"type": code, "bbox_px": [5, 6, 25, 26]}]
        },
    }


def test_conflicting_exact_images_are_all_quarantined_not_majority_voted():
    rows = [row(1), row(2, "100"), row(3, "100")]
    excluded, aliases = exact_duplicate_policy(rows, {str(i): "same" for i in range(1, 4)})
    assert len(excluded) == 3 and not aliases


def test_equivalent_duplicates_keep_one_and_trace_alias():
    excluded, aliases = exact_duplicate_policy([row(1, "100"), row(2, "100")], {"1": "x", "2": "x"})
    assert set(excluded) == {"2"} and aliases == {"2": "1"}


def test_entire_components_remain_in_one_split_and_split_is_deterministic():
    rows = [row(i) for i in range(200)]
    c = Components(r["image_id"] for r in rows)
    for i in range(0, 200, 2):
        c.union(str(i), str(i + 1))
    a = assign_group_splits(rows, c)
    b = assign_group_splits(list(reversed(rows)), c)
    assert a == b and set(a.values()) == {"train", "val", "eval"}
    assert all(a[str(i)] == a[str(i + 1)] for i in range(0, 200, 2))


def test_train_only_weights_keep_normal_and_increase_rare_defect():
    rows = [row(i, "2011") for i in range(50)] + [row(50, "100"), row(51)]
    weights, policy = class_image_weights(rows)
    assert set(weights) == {r["image_id"] for r in rows}
    assert weights["50"] > weights["0"] and weights["51"] > 0
    assert sum(weights.values()) == pytest.approx(len(rows))
    with pytest.raises(ValueError):
        class_image_weights([row(1, split="val")])


def test_validation_rare_label_sets_not_lost_and_weights_are_disjoint():
    rows = [row(i, "2011", "val") for i in range(100)] + [
        row(101, "100", "val"),
        row(102, None, "val"),
    ]
    selected = select_validation_coverage(rows, 4)
    assert {"101", "102"} <= {s["image_id"] for s in selected}
    assert len(selected) == 6
    assert sum(s["population"] / s["sample"] for s in selected) == pytest.approx(102)


def test_location_description_uses_boxes_not_claimed_expertise():
    assert "상단 왼쪽에 균열 1개" in location_summary(row(1, "100"))
    assert "보증은 아니다" in location_summary(row(2))


def test_near_screen_does_not_match_constant_images():
    a = np.ones((72, 128), dtype=np.uint8) * 100
    assert not strict_near(a, a)[0]
    b = np.arange(72 * 128, dtype=np.uint16).reshape(72, 128).astype(np.uint8)
    assert strict_near(b, b)[0]
