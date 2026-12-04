import json
import hashlib
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import pytest
from inspection import server


def test_local_http_view_excludes_gold_and_review_is_bound_to_model(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    data = tmp_path / "data/processed/test"
    data.mkdir(parents=True)
    image = tmp_path / "data/image.jpg"
    image.write_bytes(b"test image")
    row = {
        "image_id": "v1",
        "split": "val",
        "client": "C1",
        "material": "ST",
        "width_px": 100,
        "height_px": 100,
        "image_path": "data/image.jpg",
        "target_text": "SECRET GOLD",
        "skeleton": {"defects": []},
    }
    (data / "pairs.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    run = tmp_path / "outputs/test"
    folder = run / "validation/round_01"
    folder.mkdir(parents=True)
    protocol = {
        "pairs_sha256": server.file_sha(data / "pairs.jsonl"),
        "validation_selection": [{"image_id": "v1"}],
        "image_manifest": [{"image_id": "v1", "sha256": server.file_sha(image)}],
    }
    protocol["sha256"] = server.digest(protocol)
    (run / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    binding = {
        "protocol_sha": protocol["sha256"],
        "adapter_sha": "a",
        "round": 1,
        "selection_sha": server.digest(protocol["validation_selection"]),
    }
    (run / "global").mkdir()
    (run / "global/round_01.json").write_text(json.dumps(binding), encoding="utf-8")
    record = {"binding": binding, "generation": {"image_id": "v1", "text": "MODEL OUTPUT"}}
    score = {"binding": binding, "generation_sha256": server.digest([record])}
    score["score_sha256"] = server.digest(score)
    (folder / "score.json").write_text(json.dumps(score), encoding="utf-8")
    (folder / "generation_0000.json").write_text(json.dumps(record), encoding="utf-8")
    store = server.Store(data, run)
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.handler_for(store))
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{http.server_port}"
    try:
        response = urlopen(base + "/api/items").read().decode()
        assert "SECRET GOLD" not in response
        items = json.loads(response)
        assert items["items"][0]["round"] == 1
        assert urlopen(base + "/api/image?id=v1").read() == b"test image"
        with pytest.raises(HTTPError) as err:
            urlopen(base + "/api/image?id=../../secret")
        assert err.value.code == 400
        payload = json.dumps(
            {
                "image_id": "v1",
                "action": "false_positive",
                "model_binding": binding,
                "note": "표시 1 확인",
            }
        ).encode()
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + "/api/review", data=payload, method="POST"))
        assert err.value.code == 403
        saved = json.loads(
            urlopen(
                Request(
                    base + "/api/review",
                    data=payload,
                    method="POST",
                    headers={
                        "Origin": base,
                        "X-Review-Token": items["token"],
                        "Content-Type": "application/json",
                    },
                )
            ).read()
        )
        assert saved["saved"] and saved["entry"]["model_binding"] == record["binding"]
        assert not saved["entry"]["training_label_modified"]
        assert "SECRET GOLD" in (data / "pairs.jsonl").read_text(encoding="utf-8")
        with pytest.raises(ValueError, match="changed; reload"):
            store.review(
                {
                    "image_id": "v1",
                    "action": "false_positive",
                    "model_binding": {"adapter_sha": "stale"},
                }
            )
        record["generation"]["text"] = "TAMPERED"
        (folder / "generation_0000.json").write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(HTTPError) as err:
            urlopen(base + "/api/items")
        assert err.value.code == 400
        (data / "pairs.jsonl").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="Viewer data"):
            server.Store(data, run)
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def synthetic_store(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    data = tmp_path / "data/processed/test"
    data.mkdir(parents=True)
    image = tmp_path / "data/image.jpg"
    image.write_bytes(b"SYNTHETIC IMAGE ONLY")
    row = {
        "image_id": "v1",
        "split": "val",
        "client": "C1",
        "material": "ST",
        "width_px": 100,
        "height_px": 100,
        "image_path": "data/image.jpg",
        "target_text": "SECRET GOLD",
        "skeleton": {"defects": []},
    }
    (data / "pairs.jsonl").write_text(
        json.dumps(row) + "\n" + json.dumps(row | {"image_id": "unselected"}) + "\n",
        encoding="utf-8",
    )
    run = tmp_path / "outputs/test"
    run.mkdir(parents=True)
    protocol = {
        "pairs_sha256": server.file_sha(data / "pairs.jsonl"),
        "validation_selection": [{"image_id": "v1"}],
        "image_manifest": [{"image_id": "v1", "sha256": server.file_sha(image)}],
    }
    protocol["sha256"] = server.digest(protocol)
    (run / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    rules = tmp_path / "corpus/rules"
    rules.mkdir(parents=True)
    (rules / "limits_v2_pilot.csv").write_text("material,defect_code,scope\n", encoding="utf-8")
    return server.Store(data, run)


def complete_round(store, number, text=None):
    binding = {
        "protocol_sha": store.protocol["sha256"],
        "adapter_sha": f"adapter{number}",
        "round": number,
        "selection_sha": store.selection_sha,
    }
    if text is None:
        text = json.dumps(
            {
                "defects": [{"iso_code": "100", "bbox_2d": [0, 0, 10, 10]}],
                "verdict": "판정불가",
                "cited_clauses": [],
            }
        )
    record = {"binding": binding, "generation": {"image_id": "v1", "text": text}}
    folder = store.run / f"validation/round_{number:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "generation_0000.json").write_text(json.dumps(record), encoding="utf-8")
    score = {"binding": binding, "generation_sha256": server.digest([record])}
    score["score_sha256"] = server.digest(score)
    (folder / "score.json").write_text(json.dumps(score), encoding="utf-8")
    (store.run / "global").mkdir(exist_ok=True)
    (store.run / f"global/round_{number:02d}.json").write_text(
        json.dumps(binding), encoding="utf-8"
    )
    return binding, text


def test_http_partial_round_stale_review_and_foreign_host_rejected(tmp_path, monkeypatch):
    store = synthetic_store(tmp_path, monkeypatch)
    binding, _ = complete_round(store, 1)
    partial = store.run / "validation/round_02"
    partial.mkdir()
    (partial / "generation_0000.json").write_text("{}")
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.handler_for(store))
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{http.server_port}"
    try:
        assert json.loads(urlopen(base + "/api/items").read())["items"][0]["round"] == 1
        response = urlopen(base + "/api/result?id=v1").read().decode()
        assert (
            "SECRET GOLD" not in response
            and "target_text" not in response
            and "skeleton" not in response
        )
        complete_round(store, 2)
        headers = {
            "Origin": base,
            "X-Review-Token": store.token,
            "Content-Type": "application/json",
        }
        for payload in [
            {"image_id": "v1", "action": "false_positive", "model_binding": binding},
            [],
        ]:
            with pytest.raises(HTTPError) as err:
                urlopen(
                    Request(
                        base + "/api/review", data=json.dumps(payload).encode(), headers=headers
                    )
                )
            assert err.value.code == 400
        assert not (store.run / "user_review/events.jsonl").exists()
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + "/api/items", headers={"Host": "external.example"}))
        assert err.value.code == 403
        with pytest.raises(HTTPError) as err:
            urlopen(base + "/api/image?id=unselected")
        assert err.value.code == 400
        (store.run / "validation/round_01/score.json").unlink()
        (partial / "score.json").unlink()
        assert json.loads(urlopen(base + "/api/items").read())["pending"]
        with pytest.raises(HTTPError) as err:
            urlopen(base + "/api/image?id=v1")
        assert err.value.code == 400
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def test_api_empty_list_gradcam_does_not_treat_filtered_boxes_as_empty_prediction(
    tmp_path, monkeypatch
):
    store = synthetic_store(tmp_path, monkeypatch)
    response = '{"defects":[],"verdict":"판정불가","cited_clauses":[]}'
    binding, text = complete_round(store, 1, response)
    heatmap = [[0.0, 1.0]]
    record = {
        "image_id": "v1",
        "input_sha256": store.image_hashes["v1"],
        "prediction_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "target": {
            "kind": "predicted_empty_defects_list_mean_log_probability",
            "defect_index": None,
            "iso_code": None,
            "bbox_2d": None,
        },
        "status": "generated",
        "target_layer": "synthetic_layer",
        "patch_grid": [1, 2],
        "heatmap": heatmap,
        "heatmap_sha256": server.digest(heatmap),
    }
    start = text.index("[]")
    record.update(
        objective_character_span=[start, start + 2],
        objective_token_offsets=[[start, start + 3]],
        objective_token_text=text[start : start + 3],
        shared_boundary_punctuation=True,
    )
    report = {
        "schema": "followup-gradcam/v1",
        "method": "gradcam",
        "binding": binding,
        "actual_model_gradients": True,
        "expert_reviewed": False,
        "records": [record],
    }
    report["report_sha256"] = server.digest(report)
    folder = store.run / "gradcam"
    folder.mkdir()
    path = folder / "empty.json"
    path.write_text(json.dumps(report))
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.handler_for(store))
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{http.server_port}"
    try:
        result = json.loads(urlopen(base + "/api/result?id=v1").read())
        assert (
            result["empty_defects_output"]
            and result["boxes"] == []
            and result["gradcam"][0]["box_id"] is None
        )
        assert json.loads(urlopen(base + "/api/items").read())["items"][0]["gradcam_ready"]
        invalid = '{"defects":[{"iso_code":"100","bbox_2d":[0,0,0,0]}],"verdict":"판정불가","cited_clauses":[]}'
        complete_round(store, 1, invalid)
        record["prediction_text_sha256"] = hashlib.sha256(invalid.encode()).hexdigest()
        report["report_sha256"] = server.digest(
            {k: v for k, v in report.items() if k != "report_sha256"}
        )
        path.write_text(json.dumps(report))
        result = json.loads(urlopen(base + "/api/result?id=v1").read())
        assert (
            result["boxes"] == [] and not result["empty_defects_output"] and result["gradcam"] == []
        )
        assert result["gradcam_rejected_reports"] == 1
        assert not json.loads(urlopen(base + "/api/items").read())["items"][0]["gradcam_ready"]
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def test_api_gradcam_is_exposed_only_after_binding_and_checksums_match(tmp_path, monkeypatch):
    store = synthetic_store(tmp_path, monkeypatch)
    binding, text = complete_round(store, 1)
    heatmap = [[0.0, 1.0], [0.2, 0.0]]
    record = {
        "image_id": "v1",
        "input_sha256": store.image_hashes["v1"],
        "prediction_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "target": {
            "kind": "predicted_iso_code_mean_log_probability",
            "defect_index": 0,
            "iso_code": "100",
            "bbox_2d": [0, 0, 10, 10],
        },
        "status": "generated",
        "target_layer": "synthetic_layer",
        "patch_grid": [2, 2],
        "heatmap": heatmap,
        "heatmap_sha256": server.digest(heatmap),
    }
    report = {
        "schema": "followup-gradcam/v1",
        "method": "gradcam",
        "binding": binding,
        "actual_model_gradients": True,
        "expert_reviewed": False,
        "records": [record],
    }
    report["report_sha256"] = server.digest(report)
    folder = store.run / "gradcam"
    folder.mkdir()
    path = folder / "test.json"
    path.write_text(json.dumps(report))
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.handler_for(store))
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{http.server_port}"
    try:
        result = json.loads(urlopen(base + "/api/result?id=v1").read())
        assert result["gradcam"][0]["box_id"] == 1 and result["gradcam"][0]["heatmap"] == heatmap
        assert json.loads(urlopen(base + "/api/items").read())["items"][0]["gradcam_ready"]
        complete_round(store, 2)
        assert not json.loads(urlopen(base + "/api/items").read())["items"][0]["gradcam_ready"]
        (store.run / "validation/round_02/score.json").unlink()
        report["records"][0]["input_sha256"] = "wrong"
        report["report_sha256"] = server.digest(
            {k: v for k, v in report.items() if k != "report_sha256"}
        )
        path.write_text(json.dumps(report))
        result = json.loads(urlopen(base + "/api/result?id=v1").read())
        assert result["gradcam"] == [] and result["gradcam_rejected_reports"] == 1
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def test_explicit_completed_round_never_falls_back_to_baseline(tmp_path, monkeypatch):
    store = synthetic_store(tmp_path, monkeypatch)
    complete_round(store, 0)
    complete_round(store, 1)
    assert store.results(0)["v1"]["round"] == 0 and store.results()["v1"]["round"] == 1
    assert store.results(10) == {}
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.handler_for(store))
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{http.server_port}"
    try:
        listing = json.loads(urlopen(base + "/api/items?round=0").read())
        assert (
            listing["rounds"] == [0, 1]
            and listing["selected_round"] == 0
            and listing["latest_round"] == 1
        )
        baseline = json.loads(urlopen(base + "/api/result?id=v1&round=0").read())
        assert baseline["round"] == 0 and baseline["is_latest"] is False
        assert json.loads(urlopen(base + "/api/items?round=10").read())["pending"]
        for endpoint in ("result", "image"):
            with pytest.raises(HTTPError) as err:
                urlopen(base + f"/api/{endpoint}?id=v1&round=10")
            assert err.value.code in (400, 404)
        with pytest.raises(HTTPError) as err:
            urlopen(base + "/api/items?round=-1")
        assert err.value.code == 400
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)
