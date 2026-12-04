"""Collect committed loss points and completed-round metrics for charts."""

from __future__ import annotations
import json
import math
from pathlib import Path
from followup_analysis.progress import digest
from followup_analysis.round_review import build_round_review


def valid_number(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def collect_losses(report, previous, repo):
    """Keep committed log points across restarts; sidecar counters bound history."""
    if report["integrity_issues"]:
        return []
    entries = {
        (r["round"], c): t
        for r in report["rounds"]
        for c, t in r["training"].items()
        if t["status"] in ("training", "paused", "complete")
    }
    points = {}

    def add(v):
        key = (v.get("round"), v.get("client"))
        t = entries.get(key)
        if not t or not all(valid_number(v.get(k)) for k in ("steps", "rows", "mean_objective")):
            return
        if (
            v["steps"] != int(v["steps"])
            or v["rows"] != int(v["rows"])
            or not 0 < v["steps"] <= t["committed_steps"]
            or not 0 < v["rows"] <= t["committed_rows"]
        ):
            return
        pk = (*key, v["steps"])
        row = {k: v[k] for k in ("round", "client", "steps", "rows", "mean_objective")}
        row["lr"] = v.get("lr") if valid_number(v.get("lr")) else points.get(pk, {}).get("lr")
        row["source"] = v.get("source", "training_log")
        points[pk] = row

    if previous.get("protocol_sha") == report["protocol_sha"]:
        for point in previous.get("losses", []):
            add(point)
    # The public progress summary deliberately strips log paths and bindings.
    job_path = Path(report["run"]) / "JOB_STATUS.json"
    job = (
        json.loads(job_path.read_text(encoding="utf-8-sig"))
        if job_path.exists()
        else report.get("job_status_snapshot") or {}
    )
    if (
        job.get("protocol_sha") == report["protocol_sha"]
        and job.get("run_dir")
        and Path(job["run_dir"]).resolve() == Path(report["run"]).resolve()
        and job.get("stdout")
    ):
        path = Path(job["stdout"]).resolve()
        allowed = (Path(repo).resolve() / "_workspace", Path(report["run"]).resolve())
        if any(path.is_relative_to(p) for p in allowed) and path.is_file():
            # Logs contain only scalar training events here; never read checkpoint tensors.
            with path.open("rb") as stream:
                size = path.stat().st_size
                stream.seek(max(0, size - 4 * 1024 * 1024))
                if stream.tell():
                    stream.readline()
                lines = stream.read().decode("utf-8", errors="replace").splitlines()
            for line in lines:
                try:
                    v = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(v, dict) and v.get("event") == "train":
                    t = entries.get((v.get("round"), v.get("client")))
                    if t and v.get("total_rows") == t["expected_rows"]:
                        add(v)
    for (number, client), t in entries.items():
        add(
            {
                "round": number,
                "client": client,
                "steps": t["committed_steps"],
                "rows": t["committed_rows"],
                "mean_objective": t["mean_objective"],
                "source": "verified_checkpoint_sidecar",
            }
        )
    return [points[k] for k in sorted(points)]


def build_chart_data(report, previous, repo):
    review = build_round_review(report)
    rounds = review["rounds"]
    valid_rounds = {r["round"] for r in rounds}
    result = {
        "schema": "followup-live-charts/v1",
        "protocol_sha": report["protocol_sha"],
        "checked_at_utc": report["checked_at_utc"],
        "planned_rounds": report["planned_rounds"],
        "completed_training_rounds": report["completed_training_rounds"],
        "rounds": rounds,
        "losses": collect_losses(report, previous, repo),
        "learning_curve": [v for v in report["learning_curve"] if v["round"] in valid_rounds],
        "integrity_issues": report["integrity_issues"],
        "recovery": {
            "value": None,
            "status": "awaiting_compatible_controls_and_stability_checks",
            "formula": "(federated - arithmetic_mean(standalone_C1,C2,C3)) / (centralized - arithmetic_mean(standalone_C1,C2,C3))",
            "note": "No controls are connected to this chart. Never fill missing recovery with zero.",
        },
        "notes": [
            "Development-validation curves only; R0 is untrained.",
            "Missing/incomplete/unsupported results are gaps, never zero.",
            "C1/C2/C3 curves evaluate the global model on client distributions, not standalone models.",
            "Loss is the cumulative local training objective within each round/client, not validation loss or F1.",
            "Loss events are bounded by committed sidecar progress; missing log history is not reconstructed.",
            "Population-weighted counts are estimates; all sampled counts remain in the CSV.",
            "No confidence intervals or causal contribution claims are inferred here.",
        ],
    }
    result["evidence_sha256"] = digest({k: v for k, v in result.items() if k != "checked_at_utc"})
    return result
