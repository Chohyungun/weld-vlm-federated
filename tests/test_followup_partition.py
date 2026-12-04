from collections import defaultdict
from data.followup_partition import stratify_components


def test_rare_support_without_splitting_giant_component():
    rows = []
    for i in range(160):
        rows.append(
            {
                "image_id": str(i),
                "component_id": "giant" if i < 100 else str(i),
                "client": "C1",
                "skeleton": {
                    "defects": [{"type": "100" if i < 120 else "2011"}] if i < 140 else []
                },
            }
        )
    assignment, report = stratify_components(rows)
    groups = defaultdict(set)
    support = defaultdict(set)
    for r in rows:
        split = assignment[r["image_id"]]
        groups[r["component_id"]].add(split)
        support[split].update(d["type"] for d in r["skeleton"]["defects"])
    assert all(len(s) == 1 for s in groups.values())
    assert all(support[s] == {"100", "2011"} for s in ("train", "val", "eval"))
    assert assignment == stratify_components(list(reversed(rows)))[0]
    assert report["largest_component"] == 100
