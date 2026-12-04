"""Small JSON/CSV/vector-chart outputs; no radiograph or model data is embedded."""

import csv
from html import escape
import io
import json
import os
from pathlib import Path


def curve_svg(report):
    width, height = 1000, 490
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" font-size="13" fill="#222">',
        '<text x="32" y="28" font-size="19">Completed development-validation results</text>',
        f'<text x="32" y="50">{escape(report["purpose"])}; baseline R0 + {report["completed_training_rounds"]}/{report["planned_rounds"]} completed training rounds</text>',
        '<text x="32" y="70">Partial evaluations are excluded. Descriptive curves do not trigger early stopping.</text>',
    ]
    colors = ["#1263a1", "#b14428", "#27764b", "#744b9e"]
    codes = sorted({r["class"] for r in report["learning_curve"]})
    last = max(1, report["planned_rounds"])
    for panel, metric in enumerate(("recall", "f1")):
        left, top, plot_width, plot_height = 65 + panel * 490, 115, 395, 265
        lines.append(
            f'<text x="{left}" y="100" font-size="17">{metric.upper()} (population weighted)</text>'
        )
        for n in range(6):
            value = n / 5
            y = top + plot_height * (1 - value)
            lines.extend(
                [
                    f'<line x1="{left}" y1="{y}" x2="{left + plot_width}" y2="{y}" stroke="#ddd"/>',
                    f'<text x="{left - 32}" y="{y + 4}">{value:.1f}</text>',
                ]
            )
        for number in range(last + 1):
            x = left + number * plot_width / last
            lines.append(f'<text x="{x - 4}" y="{top + plot_height + 22}">{number}</text>')
        lines.append(f'<text x="{left + 160}" y="{top + plot_height + 45}">Global round</text>')
        for index, code in enumerate(codes):
            selected = [
                r
                for r in report["learning_curve"]
                if r["scope"] == "all"
                and r["class"] == code
                and r["assessable_recall"]
                and r[metric] is not None
            ]
            previous = None
            color = colors[index % len(colors)]
            for r in selected:
                x = left + r["round"] * plot_width / last
                y = top + plot_height * (1 - r[metric])
                if previous and r["round"] == previous[0] + 1:
                    lines.append(
                        f'<line x1="{previous[1]}" y1="{previous[2]}" x2="{x}" y2="{y}" stroke="{color}" stroke-width="2"/>'
                    )
                lines.append(
                    f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>Round {r["round"]}, class {escape(code)}, {metric} {r[metric]:.6f}</title></circle>'
                )
                previous = (r["round"], x, y)
    for index, code in enumerate(codes):
        x = 65 + index * 220
        lines.append(
            f'<text x="{x}" y="455" fill="{colors[index % len(colors)]}">Class {escape(code)}</text>'
        )
    lines.extend(["</g>", "</svg>"])
    return "\n".join(lines)


def write_artifacts(report, output, repo):
    output, repo = Path(output).resolve(), Path(repo).resolve()
    allowed = repo / "_workspace"
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("Analysis artifacts must be in a named _workspace directory")
    if output.is_relative_to(Path(report["run"]).resolve()):
        raise ValueError("Cannot write inside the input run")

    def guard():
        if any((repo / ".git" / name).exists() for name in ("CTO_GATE_OPEN", "MERGE_HEAD")):
            raise RuntimeError("Repository write gate or merge active")

    def save(name, text):
        guard()
        output.mkdir(parents=True, exist_ok=True)
        target = output / name
        temp = target.with_name(target.name + ".tmp")
        temp.write_text(text, encoding="utf-8", newline="")
        guard()
        os.replace(temp, target)

    save("report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    stream = io.StringIO(newline="")
    columns = [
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
    ]
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(report["learning_curve"])
    save("learning_curve.csv", stream.getvalue())
    save("learning_curve.svg", curve_svg(report))
    return [
        str(output / name) for name in ("report.json", "learning_curve.csv", "learning_curve.svg")
    ]
