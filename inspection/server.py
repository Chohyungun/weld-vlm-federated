"""Loopback-only viewer of real saved validation predictions and local review notes.

python -m inspection.server --data data/processed/followup_clean_v1_20261203 --run outputs/followup_u/clean_r10
No training/GPU commands are launched by the web server. Images remain local.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlparse, parse_qs
from inspection.evidence import prediction_evidence
from inspection.grounding import bound_record
from inspection.gradcam import bound_maps

ROOT = Path(__file__).resolve().parents[1]


from followup_core import hashing

digest = hashing.json_digest
file_sha = hashing.file_digest


class Store:
    def __init__(self, data, run):
        self.data, self.run = Path(data), Path(run)
        self.protocol = json.loads((self.run / "protocol.json").read_text(encoding="utf-8"))
        if (
            digest({k: v for k, v in self.protocol.items() if k != "sha256"})
            != self.protocol["sha256"]
        ):
            raise ValueError("Protocol checksum mismatch")
        if file_sha(self.data / "pairs.jsonl") != self.protocol["pairs_sha256"]:
            raise ValueError("Viewer data differs from trained data")
        self.selected = {s["image_id"] for s in self.protocol["validation_selection"]}
        self.selection_sha = digest(self.protocol["validation_selection"])
        self.image_hashes = {r["image_id"]: r["sha256"] for r in self.protocol["image_manifest"]}
        with (self.data / "pairs.jsonl").open(encoding="utf-8") as f:
            self.rows = {
                r["image_id"]: r
                for r in map(json.loads, f)
                if r["split"] == "val" and r["image_id"] in self.selected
            }
        if set(self.rows) != self.selected:
            raise ValueError("Validation selection missing from viewer data")
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()

    def round_results(self):
        completed = {}
        for folder in sorted((self.run / "validation").glob("round_*")):
            score_path = folder / "score.json"
            if not score_path.exists():
                continue  # Only complete, checksum-verified validation rounds.
            score = json.loads(score_path.read_text(encoding="utf-8"))
            binding = score["binding"]
            if (
                binding["protocol_sha"] != self.protocol["sha256"]
                or binding["selection_sha"] != self.selection_sha
                or folder.name != f"round_{binding['round']:02d}"
                or digest({k: v for k, v in score.items() if k != "score_sha256"})
                != score["score_sha256"]
            ):
                raise ValueError("Validation identity/checksum mismatch")
            metadata = self.run / "global" / f"round_{binding['round']:02d}.json"
            if not metadata.exists():
                raise ValueError("Global model metadata missing")
            model = json.loads(metadata.read_text(encoding="utf-8"))
            if any(model[k] != binding[k] for k in ("protocol_sha", "adapter_sha", "round")):
                raise ValueError("Model binding mismatch")
            records = [
                json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(folder.glob("generation_*.json"))
            ]
            if (
                digest(records) != score["generation_sha256"]
                or len(records) != len(self.selected)
                or {r["generation"]["image_id"] for r in records} != self.selected
                or any(r["binding"] != binding for r in records)
            ):
                raise ValueError("Saved prediction checksum/selection mismatch")
            current = {}
            for rec in records:
                g = rec["generation"]
                iid = g["image_id"]
                if iid in self.rows:
                    current[iid] = {"generation": g, "binding": binding, "round": binding["round"]}
            completed[binding["round"]] = current
        return completed

    def results(self, number=None):
        completed = self.round_results()
        if number is not None and (type(number) is not int or number < 0):
            raise ValueError("Invalid round")
        return completed.get(max(completed) if number is None and completed else number, {})

    def image_path(self, iid, number=None):
        if iid not in self.rows:
            raise ValueError("Unknown development-validation image")
        if iid not in self.results(number):
            raise ValueError("No completed model result for image")
        path = (ROOT / self.rows[iid]["image_path"]).resolve()
        if not path.is_relative_to((ROOT / "data").resolve()) or path.suffix.lower() not in (
            ".jpg",
            ".jpeg",
            ".png",
        ):
            raise ValueError("Image path outside allowed data root")
        if file_sha(path) != self.image_hashes.get(iid):
            raise ValueError("Displayed image differs from model input")
        return path

    def review(self, value):
        if not isinstance(value, dict):
            raise ValueError("Review must be an object")
        iid = value.get("image_id")
        action = value.get("action")
        note = value.get("note", "")
        if iid not in self.rows or action not in (
            "needs_review",
            "false_positive",
            "missed_defect",
            "usable_suggestion",
        ):
            raise ValueError("Invalid review target or action")
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError("Invalid review note")
        result = self.results().get(iid)
        if result is None:
            raise ValueError("No model output to review")
        if value.get("model_binding") != result["binding"]:
            raise ValueError("Model output changed; reload before reviewing")
        entry = {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "image_id": iid,
            "action": action,
            "note": note,
            "model_binding": result["binding"],
            "expert_review": False,
            "training_label_modified": False,
        }
        with self.lock:
            if any((ROOT / ".git" / n).exists() for n in ("CTO_GATE_OPEN", "MERGE_HEAD")):
                raise ValueError("Repository write gate active")
            folder = self.run / "user_review"
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def grounding(self, iid, result, evidence):
        accepted = []
        rejected = 0
        for path in sorted((self.run / "grounding").glob("*.json")):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                if any(
                    report.get(k) != result["binding"][k]
                    for k in ("protocol_sha", "adapter_sha", "round")
                ):
                    continue
                for record in report.get("records", []):
                    if record.get("image_id") != iid:
                        continue
                    clean = bound_record(
                        record,
                        image_id=iid,
                        input_sha=self.image_hashes[iid],
                        generation=result["generation"],
                        boxes=evidence["boxes"],
                        width=int(self.rows[iid]["width_px"]),
                        height=int(self.rows[iid]["height_px"]),
                    )
                    clean["report_sha256"] = file_sha(path)
                    accepted.append(clean)
            except (ValueError, KeyError, TypeError, AttributeError):
                rejected += 1
        return accepted, rejected

    def gradcam(self, iid, result, evidence):
        latest = {}
        rejected = 0
        for path in sorted((self.run / "gradcam").glob("*.json")):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                if report.get("binding") != result["binding"]:
                    continue
                for record in bound_maps(
                    report,
                    binding=result["binding"],
                    image_id=iid,
                    input_sha=self.image_hashes[iid],
                    generation=result["generation"],
                    boxes=evidence["boxes"],
                    row_sha=digest(self.rows[iid]),
                ):
                    latest[record["box_id"]] = record
            except (ValueError, KeyError, TypeError, AttributeError):
                rejected += 1
        return list(latest.values()), rejected

    def gradcam_ready_ids(self, results):
        candidates = set()
        for path in (self.run / "gradcam").glob("*.json"):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                candidates.update(
                    record["image_id"]
                    for record in report.get("records", [])
                    if isinstance(record, dict) and record.get("image_id") in results
                )
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
        ready = set()
        for iid in candidates:
            result = results[iid]
            evidence = prediction_evidence(
                result["generation"]["text"],
                self.rows[iid],
                ROOT / "corpus/rules/limits_v2_pilot.csv",
            )
            maps, _ = self.gradcam(iid, result, evidence)
            if any(record["status"] == "generated" for record in maps):
                ready.add(iid)
        return ready


def handler_for(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, value, kind="application/json; charset=utf-8"):
            raw = (
                value
                if isinstance(value, bytes)
                else json.dumps(value, ensure_ascii=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'",
            )
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                return self.reply(403, {"error": "127.0.0.1 주소로 접속해 주세요."})
            try:
                path = urlparse(self.path)
                args = parse_qs(path.query)
                if path.path == "/":
                    return self.reply(
                        200,
                        (Path(__file__).parent / "index.html").read_bytes(),
                        "text/html; charset=utf-8",
                    )
                raw_round = args.get("round", ["latest"])[0]
                number = None if raw_round == "latest" else int(raw_round)
                if number is not None and number < 0:
                    raise ValueError("Invalid round")
                if path.path == "/api/items":
                    completed = store.round_results()
                    latest = max(completed, default=None)
                    chosen = latest if number is None else number
                    results = completed.get(chosen, {})
                    ready = store.gradcam_ready_ids(results)
                    return self.reply(
                        200,
                        {
                            "token": store.token,
                            "items": [
                                {
                                    "image_id": i,
                                    "material": store.rows[i]["material"],
                                    "round": r["round"],
                                    "gradcam_ready": i in ready,
                                }
                                for i, r in sorted(results.items())
                            ],
                            "pending": not bool(results),
                            "expert_reviewed": False,
                            "rounds": sorted(completed),
                            "latest_round": latest,
                            "selected_round": chosen,
                            "planned_rounds": store.protocol.get("config", {}).get("rounds"),
                        },
                    )
                iid = args.get("id", [""])[0]
                if path.path == "/api/image":
                    return self.reply(200, store.image_path(iid, number).read_bytes(), "image/jpeg")
                if path.path == "/api/result":
                    completed = store.round_results()
                    latest = max(completed, default=None)
                    r = completed.get(latest if number is None else number, {}).get(iid)
                    if r is None:
                        return self.reply(404, {"error": "저장된 모델 결과가 없습니다."})
                    evidence = prediction_evidence(
                        r["generation"]["text"],
                        store.rows[iid],
                        ROOT / "corpus/rules/limits_v2_pilot.csv",
                    )
                    grounding, rejected = store.grounding(iid, r, evidence)
                    gradcam, rejected_cam = store.gradcam(iid, r, evidence)
                    return self.reply(
                        200,
                        {
                            **evidence,
                            "image_id": iid,
                            "round": r["round"],
                            "grounding": grounding,
                            "grounding_rejected_reports": rejected,
                            "gradcam": gradcam,
                            "gradcam_rejected_reports": rejected_cam,
                            "model_binding": r["binding"],
                            "is_latest": r["round"] == latest,
                            "width": store.rows[iid]["width_px"],
                            "height": store.rows[iid]["height_px"],
                        },
                    )
                self.reply(404, {"error": "Not found"})
            except (ValueError, KeyError, FileNotFoundError):
                self.reply(400, {"error": "요청한 자료를 확인할 수 없습니다."})

        def do_POST(self):
            expected = f"http://127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
                or self.path != "/api/review"
                or self.headers.get("X-Review-Token") != store.token
                or self.headers.get("Origin") != expected
            ):
                return self.reply(403, {"error": "같은 로컬 화면에서만 검토를 저장할 수 있습니다."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Invalid size")
                value = json.loads(self.rfile.read(length))
                entry = store.review(value)
                self.reply(200, {"saved": True, "entry": entry})
            except (ValueError, KeyError):
                self.reply(400, {"error": "검토 내용을 확인해 주세요."})

    return Handler


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--port", type=int, default=8871)
    a = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler_for(Store(a.data, a.run)))
    print(f"Local inspection viewer: http://127.0.0.1:{a.port}", flush=True)
    server.serve_forever()
