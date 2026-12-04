"""Render loss and metric curves from committed run records."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from html import escape
import io
import json
import os
from pathlib import Path


CLASSES = {"100": "Crack", "2011": "Porosity", "301": "Slag", "401": "Lack of fusion"}
COLORS = ["#2864b4", "#d16b22", "#168578", "#8c57b6", "#c74662"]


from followup_analysis.chart_data import (
    valid_number as valid_number,
    collect_losses as collect_losses,
    build_chart_data as build_chart_data,
)


def render_figure(data):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 17), layout="constrained", facecolor="#f5f7fa")
    axes = fig.subplots(4, 2)
    fig.suptitle(
        f"Weld VLM | training & validation\nCompleted rounds: {data['completed_training_rounds']} / {data['planned_rounds']}",
        fontsize=21,
        fontweight="bold",
    )
    rows = data["rounds"]
    xs = [r["round"] for r in rows]

    def panel(ax, title, ylabel, *, round_axis=True):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
        ax.set_facecolor("white")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlabel(
            "Global round (R0 = untrained)" if round_axis else "Local optimizer step", fontsize=10
        )
        if round_axis:
            ax.set_xlim(-0.25, max(1, max(xs, default=0)) + 0.25)
            ax.set_xticks(range(max(1, max(xs, default=0)) + 1))

    def line(ax, x, values, label, color):
        # NaN breaks lines at unsupported/missing results instead of joining across gaps.
        ys = [v if v is not None else float("nan") for v in values]
        ax.plot(x, ys, "o-", label=label, color=color, linewidth=1.8, markersize=4)

    ax = axes[0, 0]
    panel(ax, "Overall Macro-F1", "F1 (population weighted)")
    line(ax, xs, [r["macro_f1"] for r in rows], "Primary", COLORS[0])
    line(
        ax, xs, [r["failure_sensitivity_macro_f1"] for r in rows], "Failure sensitivity", COLORS[4]
    )
    for j, metric in enumerate(("recall", "f1")):
        ax = axes[0, 1] if j == 0 else axes[1, 0]
        panel(ax, f"Per-defect {metric.upper()}", f"{metric} (population weighted)")
        for index, (code, name) in enumerate(CLASSES.items()):
            vals = [r["classes"]["all"].get(code, {}) for r in rows]
            line(
                ax,
                xs,
                [v.get(metric) if v.get("support_boxes", 0) > 0 else None for v in vals],
                name,
                COLORS[index],
            )
    ax = axes[1, 1]
    panel(ax, "Global model on each client distribution", "Macro-F1 (supported classes)")
    for index, client in enumerate(("C1", "C2", "C3")):
        line(ax, xs, [r["scope_macro_f1"].get(client) for r in rows], client, COLORS[index])
    ax = axes[2, 0]
    panel(ax, "Missed defects (FN)", "FN (population-weighted estimate)")
    for index, (code, name) in enumerate(CLASSES.items()):
        line(
            ax, xs, [r["classes"]["all"].get(code, {}).get("fn") for r in rows], name, COLORS[index]
        )
    ax = axes[2, 1]
    panel(ax, "False alarms & failed responses", "Image rate (population weighted)")
    for index, (key, label) in enumerate(
        (
            ("normal_false_positive_image_rate", "Normal image false positive"),
            ("parse_failure_rate_population_weighted", "Parse failure"),
        )
    ):
        line(ax, xs, [r["image_level"]["all"].get(key) for r in rows], label, COLORS[index])
    for index, (metric, title, ylabel) in enumerate(
        (
            (
                "mean_objective",
                "Training loss: cumulative mean within each R / client",
                "Training objective",
            ),
            ("lr", "Learning rate", "Learning rate"),
        )
    ):
        ax = axes[3, index]
        panel(ax, title, ylabel, round_axis=False)
        groups = sorted({(r["round"], r["client"]) for r in data["losses"]})
        for j, (number, client) in enumerate(groups):
            subset = [v for v in data["losses"] if (v["round"], v["client"]) == (number, client)]
            line(
                ax,
                [v["steps"] for v in subset],
                [v[metric] for v in subset],
                f"R{number} {client}",
                COLORS[j % len(COLORS)],
            )
        if not groups:
            ax.text(0.5, 0.5, "Awaiting saved training events", ha="center", transform=ax.transAxes)
    for ax in axes.flat:
        ax.set_ylim(bottom=0)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, loc="upper right", ncol=2 if len(handles) > 4 else 1)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[2, 1]):
        top = ax.get_ylim()[1]
        ax.set_ylim(0, min(1.05, max(0.05, top)))
    if not rows:
        for ax in axes[:3].flat:
            ax.text(
                0.5,
                0.5,
                "No verified completed evaluation",
                ha="center",
                transform=ax.transAxes,
                color="#995000",
            )
    elif not data["completed_training_rounds"]:
        for ax in axes[:3].flat:
            ax.text(
                0.03,
                0.87,
                "R0 only; first trained round pending",
                transform=ax.transAxes,
                fontsize=9,
                color="#995000",
            )
    fig.supxlabel(
        "Development validation only. Different panels use different y-axis ranges. Loss decrease does not establish detection improvement.",
        fontsize=10,
    )
    return fig


def write_live_charts(report, output, repo):
    output, repo = Path(output).resolve(), Path(repo).resolve()
    if not output.is_relative_to(repo / "_workspace") or output == repo / "_workspace":
        raise ValueError("Live charts require a named _workspace directory")
    if output.is_relative_to(Path(report["run"]).resolve()):
        raise ValueError("Cannot write inside the input run")

    def guard():
        if any((repo / ".git" / name).exists() for name in ("CTO_GATE_OPEN", "MERGE_HEAD")):
            raise RuntimeError("Repository write gate or merge active")

    target = output / "metrics.json"
    previous = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    data = build_chart_data(report, previous, repo)
    names = (
        "metrics.json",
        "training_loss.csv",
        "round_metrics.csv",
        "overview.png",
        "overview.svg",
        "index.html",
    )
    if previous.get("evidence_sha256") == data["evidence_sha256"] and all(
        (output / n).exists() for n in names
    ):
        return {
            "changed": False,
            "path": str(output / "index.html"),
            "loss_points": len(data["losses"]),
        }
    guard()
    output.mkdir(parents=True, exist_ok=True)

    def save(name, content):
        guard()
        temp = output / (name + ".tmp")
        temp.write_text(content, encoding="utf-8", newline="")
        guard()
        os.replace(temp, output / name)

    def table(name, rows, fields):
        stream = io.StringIO(newline="")
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        save(name, stream.getvalue())

    fig = render_figure(data)
    try:
        for ext in ("png", "svg"):
            guard()
            temp = output / f"overview.{ext}.tmp"
            fig.savefig(temp, format=ext, dpi=130, facecolor=fig.get_facecolor())
            guard()
            os.replace(temp, output / f"overview.{ext}")
    finally:
        fig.clear()
    table(
        "training_loss.csv",
        data["losses"],
        ["round", "client", "steps", "rows", "mean_objective", "lr", "source"],
    )
    table(
        "round_metrics.csv",
        data["learning_curve"],
        [
            "round",
            "role",
            "scope",
            "weighting",
            "class",
            "tp",
            "fp",
            "fn",
            "support_boxes",
            "support_images_sample",
            "precision",
            "recall",
            "miss_rate",
            "f1",
            "assessable_recall",
        ],
    )
    kst = (
        datetime.fromisoformat(data["checked_at_utc"].replace("Z", "+00:00"))
        .astimezone(timezone(timedelta(hours=9)))
        .strftime("%Y-%m-%d %H:%M KST")
    )
    status = (
        " / ".join(str(v) for v in data["integrity_issues"])
        or "저장된 평가 결과와 체크포인트 기록을 대조했습니다."
    )
    html = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60"><title>용접 VLM 학습 지표</title>
<style>body{font-family:system-ui,'Malgun Gothic',sans-serif;background:#f5f7fa;color:#18273c;max-width:1250px;margin:36px auto;padding:0 24px;line-height:1.6}h1{font-size:30px;margin-bottom:8px}section{background:white;border:1px solid #dde4ed;border-radius:12px;padding:18px 24px;margin:18px 0}a{color:#235da0}img{width:100%;height:auto;border-radius:12px}small{color:#52647b}.pending{border-left:5px solid #d29725}</style>
<h1>용접 VLM 학습 지표</h1>"""
    html += f"<small>결과 갱신: {kst} · 학습 완료 {data['completed_training_rounds']}/{data['planned_rounds']}라운드 · 저장 손실 {len(data['losses'])}개 지점</small>"
    html += "<section>학습 손실은 체크포인트 기록이 생길 때, F1·재현율은 라운드 평가가 끝날 때 갱신됩니다. 이 페이지는 60초마다 다시 읽습니다. R0는 학습 전 기준점이며 미완료 라운드에는 점을 찍지 않습니다.</section>"
    html += '<section class="pending"><b>회복률: 계산 대기</b><br>같은 조건의 단독 C1·C2·C3와 중앙집중 대조군 및 분모 안정성 확인이 필요합니다. 현재 그래프에는 대조군이 연결돼 있지 않습니다.</section>'
    html += f'<img src="overview.png?v={data["evidence_sha256"][:12]}" alt="라운드별 F1, 재현율, 결함별 누락, 참여자 분포별 성능, 오류율과 학습 손실 및 학습률 그래프">'
    html += "<section><b>읽을 때 구분할 점</b><ul><li>C1·C2·C3 곡선은 글로벌 모델을 각 참여자 분포에서 평가한 값입니다. 단독모델 성능이나 제공한 기여를 뜻하지 않습니다.</li><li>손실은 각 라운드·참여자 학습 시작부터의 누적 평균입니다. 검증 손실이나 검출 F1과는 다른 값입니다.</li><li>작은 변화도 보이도록 패널별 세로축 범위가 다릅니다. 추세에 대한 통계적 유의성은 이 그림에서 판정하지 않습니다.</li><li>평가 표본의 TP·FP·FN과 모집단 가중 추정값은 CSV에서 구분해 제공합니다. 최종 시험 점수는 라운드 진행 판단용 곡선에 섞지 않습니다.</li></ul></section>"
    html += f'<section><b>원자료</b> · <a href="round_metrics.csv">라운드별 지표 CSV</a> · <a href="training_loss.csv">학습 손실 CSV</a> · <a href="metrics.json">JSON</a> · <a href="overview.svg">벡터 그래프 SVG</a><p>{escape(status)}</p></section></html>'
    save("index.html", html)
    # Receipt is last: failed rendering must remain retryable.
    save("metrics.json", json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return {"changed": True, "path": str(output / "index.html"), "loss_points": len(data["losses"])}
