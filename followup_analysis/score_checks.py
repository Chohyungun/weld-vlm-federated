"""Check metric arithmetic, sampling weights and saved evaluation identities."""

from __future__ import annotations
from collections import Counter
import json
import math
from pathlib import Path


from followup_core import hashing

digest = hashing.json_digest
file_sha = hashing.file_digest


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def finite(value, *, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a finite number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name}: invalid value")
    return float(value)


def ratio(a, b):
    return a / b if b else None


def same_number(actual, expected, name):
    if expected is None:
        if actual is not None:
            raise ValueError(f"{name}: undefined result was given a number")
    elif actual is None or not math.isclose(
        finite(actual, name=name), expected, rel_tol=1e-10, abs_tol=1e-12
    ):
        raise ValueError(f"{name}: inconsistent arithmetic")


def checked_classes(data, classes):
    if set(data) != set(classes):
        raise ValueError("Class coverage differs from protocol")
    for code, metric in data.items():
        a, b, c = (finite(metric[k], name=f"{code}.{k}") for k in ("tp", "fp", "fn"))
        expected = {
            "support_boxes": a + c,
            "precision": ratio(a, a + b),
            "recall": ratio(a, a + c),
            "miss_rate": ratio(c, a + c),
            "f1": ratio(2 * a, 2 * a + b + c),
        }
        for key, value in expected.items():
            same_number(metric[key], value, f"{code}.{key}")
        if metric["assessable_recall"] != bool(a + c):
            raise ValueError(f"{code}: recall support flag differs")
        finite(metric["support_images_sample"], name=f"{code}.support_images_sample")
    return data


def check_overall(summary, table, classes):
    supported = [code for code in classes if table[code]["support_boxes"] > 0]
    if (
        list(summary["classes_in_macro"]) != supported
        or summary["macro_support_rule"] != "gold_support"
    ):
        raise ValueError("Macro averaging support rule differs")
    for code in classes:
        for key in ("tp", "fp", "fn"):
            same_number(
                summary["per_class_counts"][code][key], table[code][key], f"{code}.overall.{key}"
            )
        same_number(
            summary["per_class_counts"][code]["support"],
            table[code]["support_boxes"],
            f"{code}.overall.support",
        )
        same_number(summary["per_class_f1"][code], table[code]["f1"], f"{code}.overall.f1")
    same_number(
        summary["macro_f1"],
        ratio(sum(table[c]["f1"] for c in supported), len(supported)),
        "macro_f1",
    )
    a, b, c = (sum(v[k] for v in table.values()) for k in ("tp", "fp", "fn"))
    same_number(summary["micro_f1"], ratio(2 * a, 2 * a + b + c), "micro_f1")


def selection_index(selection, *, final=False):
    by_id = {s["image_id"]: s for s in selection}
    if len(by_id) != len(selection) or not selection:
        raise ValueError("Validation selection is empty or duplicates IDs")
    strata = Counter(s["stratum"] for s in selection)
    for s in selection:
        n = finite(s["sample"], name="sample", minimum=1)
        population = finite(s["population"], name="population", minimum=1)
        if (final and (n != 1 or population != 1)) or (
            not final and (n != strata[s["stratum"]] or population < n or ":" not in s["stratum"])
        ):
            raise ValueError("Selection stratum sample/population mismatch")
    return by_id


def selected_metadata(path, selection, split):
    expected = {s["image_id"] for s in selection}
    found = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["image_id"] not in expected:
                continue
            if row["image_id"] in found or row["split"] != split:
                raise ValueError("Selected evaluation metadata duplicates or uses wrong split")
            found[row["image_id"]] = {
                "client": row["client"],
                "normal": not row["skeleton"]["defects"],
            }
    if set(found) != expected:
        raise ValueError("Selected evaluation metadata is missing")
    for s in selection:
        if s["stratum"].split(":", 1)[0] != found[s["image_id"]]["client"]:
            raise ValueError("Selection client differs from pair metadata")
    return found


def global_metadata(run, protocol, number):
    path = run / "global" / f"round_{number:02d}.json"
    if not path.exists():
        return None
    state = read_json(path)
    if (
        state["protocol_sha"] != protocol["sha256"]
        or state["round"] != number
        or not isinstance(state.get("adapter_sha"), str)
        or not path.with_suffix(".pt").is_file()
    ):
        raise ValueError("Global checkpoint sidecar identity/file mismatch")
    if number:
        parent = read_json(run / "global" / f"round_{number - 1:02d}.json")
        if state["parent_sha"] != parent["adapter_sha"]:
            raise ValueError("Global parent identity mismatch")
    return state
