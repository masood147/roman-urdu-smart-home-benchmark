"""Create the frozen held-out condition-comparison figure without recomputation."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "final" / "pilot_v0_4_freeze_1" / "metrics.json"
OUTPUT = ROOT / "research" / "figures" / "final_condition_comparison_v0_4.png"


def main() -> int:
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    conditions = ["C1_raw", "C2_normalized", "C3_normalized_validated"]
    labels = ["C1 Raw", "C2 Normalized", "C3 + Validation"]
    metric_names = [
        "exact_structured_action_match",
        "valid_execution_success_rate",
        "rejection_accuracy",
        "clarification_recall",
    ]
    display = ["Exact structure", "Valid execution", "Rejection accuracy", "Clarification recall"]
    values = []
    for condition in conditions:
        overall = {item["metric"]: item["value"] for item in data["conditions"][condition]["overall"]}
        values.append([overall[name] for name in metric_names])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (1800, 850), "white")
    draw = ImageDraw.Draw(canvas)
    regular = ImageFont.truetype("arial.ttf", 28)
    small = ImageFont.truetype("arial.ttf", 23)
    bold = ImageFont.truetype("arialbd.ttf", 34)
    draw.text((900, 35), "Held-out performance by processing condition (61 commands)", font=bold, fill="#111827", anchor="ma")
    plot_left, plot_top, plot_right, plot_bottom = 120, 150, 1730, 690
    for tick in range(0, 11, 2):
        value = tick / 10
        y = plot_bottom - value * (plot_bottom - plot_top)
        draw.line((plot_left, y, plot_right, y), fill="#D1D5DB", width=2)
        draw.text((95, y), f"{value:.1f}", font=small, fill="#374151", anchor="rm")
    colors = ["#64748B", "#0EA5E9", "#00629B"]
    group_width = (plot_right - plot_left) / len(display)
    bar_width = 78
    for metric_index, metric_label in enumerate(display):
        center = plot_left + group_width * (metric_index + 0.5)
        for condition_index, (row, color) in enumerate(zip(values, colors)):
            value = row[metric_index]
            x0 = center + (condition_index - 1) * (bar_width + 8) - bar_width / 2
            y0 = plot_bottom - value * (plot_bottom - plot_top)
            draw.rectangle((x0, y0, x0 + bar_width, plot_bottom), fill=color)
            draw.text((x0 + bar_width / 2, y0 - 8), f"{value:.2f}", font=small, fill="#111827", anchor="mb")
        draw.text((center, plot_bottom + 24), metric_label, font=small, fill="#111827", anchor="ma")
    legend_x = 430
    for label, color in zip(labels, colors):
        draw.rectangle((legend_x, 95, legend_x + 30, 120), fill=color)
        draw.text((legend_x + 42, 108), label, font=regular, fill="#111827", anchor="lm")
        legend_x += 360
    canvas.save(OUTPUT)
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
