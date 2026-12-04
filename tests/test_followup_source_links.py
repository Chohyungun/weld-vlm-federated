"""Failure injection for source joins; fixtures contain JSON, never image pixels."""

from copy import deepcopy
import hashlib
import json
import zipfile

import pytest

from data.convert.tiling import plan_tile
from followup_quality.source_links import (
    label_record,
    recompute_plan,
    scan_label_archives,
    selected_ids,
    verify_link,
)


def payload(identifier=123, filename="RT_AL_00_987"):
    return {
        "info": {"id": identifier, "type": "RT", "material": "AL"},
        "image_data": {"file_name": filename, "format": "jpg", "width": 1280, "height": 720},
        "annotations": [
            {
                "class": "normal",
                "case": "",
                "coordinate": {"x": [0, 1279, 1279, 0], "y": [0, 0, 719, 719]},
            }
        ],
    }


def fixture():
    source = label_record(
        payload(), archive="TL_RTAL_정상.zip", member="/RT_AL_00_987.json", blob_sha="a" * 64
    )
    receipt = {
        "image_id": "aihub71761:123",
        "label_archive": "TL_RTAL_정상.zip",
        "original_image_archive": "Training__TS_RTAL_정상.zip",
        "original_image_member": "/RT_AL_00_987.jpg",
        "original_member_sha256": "b" * 64,
        "input_path": "data/interim/tiles_v1/RT/AL/123.jpg",
        "input_sha256": "c" * 64,
        "crop": [0, 0, 1280, 720],
    }
    encoding = {
        "image_id": "aihub71761:123",
        "rel_path": receipt["input_path"],
        "sha256": "c" * 64,
        "width_px": 1280,
        "height_px": 720,
        "reason": "ok",
        "box": [0, 0, 1280, 720],
    }
    row = {
        "image_id": "aihub71761:123",
        "image_path": receipt["input_path"],
        "material": "AL",
        "expert_reviewed": False,
        "skeleton": {"defects": [], "verdict": None},
    }
    return {
        "image_id": row["image_id"],
        "source_matches": [source],
        "receipt": receipt,
        "encoding": encoding,
        "row": row,
        "plan": {"box": receipt["crop"], "reason": "ok"},
    }


def test_original_explicit_filename_alias_is_valid():
    result = verify_link(**fixture())
    assert result["passed"]
    assert result["classification"] == "confirmed_original_filename_alias"
    assert not result["source_image_bytes_reopened"]
    assert not result["annotation_semantics_expert_validated"]


@pytest.mark.parametrize(
    ("part", "field", "value", "failure"),
    [
        ("receipt", "original_image_member", "/RT_AL_00_123.jpg", "source_filename_link_mismatch"),
        ("receipt", "original_image_member", "/RT_AL_00_987.png", "source_file_format_mismatch"),
        (
            "receipt",
            "original_image_archive",
            "Validation__VS_RTAL_정상.zip",
            "image_archive_pairing_mismatch",
        ),
        ("receipt", "label_archive", "VL_RTAL_정상.zip", "label_archive_link_mismatch"),
        ("receipt", "image_id", "aihub71761:987", "record_id_link_mismatch"),
        (
            "encoding",
            "rel_path",
            "data/interim/tiles_v1/RT/AL/987.jpg",
            "output_id_material_path_mismatch",
        ),
        ("encoding", "sha256", "d" * 64, "encode_input_digest_mismatch"),
        ("encoding", "box", [8, 0, 1288, 720], "saved_crop_link_mismatch"),
        ("encoding", "width_px", 640, "encoded_dimensions_mismatch"),
        ("row", "material", "ST", "retained_material_or_id_mismatch"),
        ("row", "expert_reviewed", True, "unsupported_diagnosis_or_expert_claim"),
        ("plan", "box", [8, 0, 1288, 720], "production_tile_plan_mismatch"),
    ],
)
def test_bad_link_is_rejected(part, field, value, failure):
    args = fixture()
    args[part][field] = value
    result = verify_link(**args)
    assert not result["passed"]
    assert failure in result["violations"]


def test_two_source_labels_with_same_id_are_not_first_wins():
    args = fixture()
    second = deepcopy(args["source_matches"][0])
    second["file_name"] = "RT_AL_00_111"
    args["source_matches"].append(second)
    result = verify_link(**args)
    assert not result["passed"]
    assert result["classification"] == "unresolved_source_link"


def test_missing_source_is_not_confirmed_from_receipts_alone():
    args = fixture()
    args["source_matches"] = []
    assert not verify_link(**args)["passed"]


def test_quarantine_is_distinct_from_retained():
    args = fixture()
    args["quarantine"] = {"image_id": args["image_id"], "reason": "conflicting_labels"}
    assert not verify_link(**args)["passed"]
    args["row"] = None
    result = verify_link(**args)
    assert result["passed"]
    assert result["release_membership"] == "quarantined"
    assert result["quarantine_reason"] == "conflicting_labels"


def test_valid_source_class_count_cannot_be_silently_dropped():
    args = fixture()
    args["source_matches"][0]["class_counts"] = {"100": 1}
    args["source_matches"][0]["is_normal"] = False
    result = verify_link(**args)
    assert "retained_source_class_counts" in result["violations"]


def test_scan_original_json_preserves_duplicate_ids_and_checks_digest(tmp_path):
    path = tmp_path / "TL_RTAL_fixture.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("/RT_AL_00_987.json", json.dumps(payload()))
        archive.writestr("/RT_AL_00_111.json", json.dumps(payload(filename="RT_AL_00_111")))
        archive.writestr("/RT_AL_00_222.json", json.dumps(payload(222, "RT_AL_00_222")))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    records, stats, errors = scan_label_archives(
        [path], {"aihub71761:123"}, expected_hashes={path.name: digest}
    )
    assert len(records["aihub71761:123"]) == 2
    assert stats[0]["json_members_read"] == 3
    assert stats[0]["selected_records"] == 2
    assert not errors
    _, _, errors = scan_label_archives(
        [path], {"aihub71761:123"}, expected_hashes={path.name: "0" * 64}
    )
    assert errors[0]["reason"] == "source_archive_digest_changed"


def test_scanner_refuses_image_archive_name_before_open(tmp_path):
    path = tmp_path / "Training__TS_RTAL_fixture.zip"
    path.write_bytes(b"not opened as ZIP")
    with pytest.raises(ValueError, match="bounded label ZIP"):
        scan_label_archives([path], {"aihub71761:123"})


def test_planner_uses_original_geometry_and_id_without_image_access():
    source = label_record(payload(), archive="TL_RTAL_정상.zip", member="x.json", blob_sha="a" * 64)
    spec = {"tile_w": 1280, "tile_h": 720, "stride_x": 640, "align": 8, "seed": 20260825}
    result = recompute_plan(source, spec, plan_tile)
    assert result == {
        "box": [0, 0, 1280, 720],
        "reason": "ok",
        "n_candidates": 1,
        "source_band_bbox": [0, 0, 1279, 719],
    }
    source["width"], source["height"] = 3374, 950
    source["image_id"] = "aihub71761:8304898"
    source["polygons"] = [([8, 3369, 3369], [267, 267, 505])]
    result = recompute_plan(source, spec, plan_tile)
    assert result["box"] == [1920, 24, 3200, 744]
    assert result["n_candidates"] == 5


def test_selection_covers_aliases_even_when_quarantined():
    args = fixture()
    direct = deepcopy(args["receipt"])
    direct["image_id"] = "aihub71761:987"
    retained = deepcopy(args["row"])
    retained["image_id"] = direct["image_id"]
    chosen, aliases, contracts = selected_ids([args["receipt"], direct], [retained])
    assert aliases == ["aihub71761:123"]
    assert chosen == ["aihub71761:123", "aihub71761:987"]
    assert contracts == 1


def test_invalid_or_unmapped_source_annotations_remain_visible():
    original = payload()
    original["annotations"][0]["class"] = "defect"
    original["annotations"][0]["case"] = "new_unknown_class"
    record = label_record(
        original, archive="TL_RTAL_fixture.zip", member="x.json", blob_sha="a" * 64
    )
    assert record["geometry_parse_notes"] == ["unmapped_defect_case:newunknownclass"]
    original["annotations"][0]["case"] = "crack"
    original["annotations"][0]["coordinate"]["x"] = []
    record = label_record(
        original, archive="TL_RTAL_fixture.zip", member="x.json", blob_sha="a" * 64
    )
    assert record["geometry_parse_notes"] == ["invalid_defect_polygon"]
