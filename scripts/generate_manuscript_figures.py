from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#6B7280"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
})

# Figure 1: dataset split and validity composition.
audit = json.loads((ROOT / "data" / "v1_2" / "frozen" / "synthetic_v1_2_freeze_1" / "integrity_audit.json").read_text(encoding="utf-8"))
splits = ["Train", "Validation", "Test"]
keys = ["train", "validation", "test"]
valid = [audit["per_split"][key]["validity"]["valid"] for key in keys]
invalid = [audit["per_split"][key]["commands"] - valid[i] for i, key in enumerate(keys)]
fig, ax = plt.subplots(figsize=(3.5, 2.55))
x = np.arange(3)
ax.bar(x, valid, color=BLUE, label="Valid")
ax.bar(x, invalid, bottom=valid, color=ORANGE, label="Five non-valid classes")
for i, total in enumerate([4200, 900, 900]):
    ax.text(i, total + 70, f"{total:,}\n({[350,75,75][i]} groups)", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x, splits)
ax.set_ylabel("Commands")
ax.set_title("Group-isolated v1.2 dataset (6,000 commands; 500 groups)")
ax.set_ylim(0, 4800)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "fig1_dataset_split")

# Figure 2: validation safety–coverage frontier.
points = [
    ("No verifier", 11, 21, 32, GRAY),
    ("Llama", 9, 3, 12, BLUE),
    ("Qwen", 10, 5, 15, ORANGE),
    ("Dual", 8, 2, 10, PURPLE),
    ("Contrastive Llama", 9, 2, 11, GREEN),
]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
offsets = {
    "No verifier": (5, 4),
    "Llama": (5, -2),
    "Qwen": (12, 12),
    "Dual": (5, 3),
    "Contrastive Llama": (-8, 20),
}
for label, correct, unsafe, executions, color in points:
    ax.scatter(unsafe, correct, s=40 + executions * 4, color=color, edgecolor="black", linewidth=0.5, zorder=3)
    ax.annotate(label, (unsafe, correct), xytext=offsets[label], textcoords="offset points", fontsize=7.5,
                ha="right" if label == "Contrastive Llama" else "left")
ax.set_xlabel("Unsafe executions (lower is better)")
ax.set_ylabel("Correct executions (higher is better)")
ax.set_title("Validation safety–coverage operating points")
ax.set_xlim(0, 23)
ax.set_ylim(5, 12)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "fig2_safety_coverage_frontier")

# Figure 3: locked-final multi-label error taxonomy.
errors = audit_path = json.loads((ROOT / "results" / "phase2" / "final_diverse_v1_2" / "cost_and_error_analysis.json").read_text(encoding="utf-8"))["error_taxonomy"]
labels = ["Wrong final\nvalidity", "Valid request\nwithheld", "Wrong\nlocation", "Wrong\naction", "Unsafe\nallow", "Wrong device", "Wrong value"]
values = [errors["wrong_final_validity"], errors["valid_request_withheld"], errors["wrong_location"], errors["wrong_action"], errors["unsafe_allow"], errors["wrong_device"], errors["wrong_value"]]
colors = [RED, ORANGE, BLUE, BLUE, RED, BLUE, BLUE]
fig, ax = plt.subplots(figsize=(3.5, 2.75))
y = np.arange(len(labels))
ax.barh(y, values, color=colors)
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlabel("Commands (multi-label counts)")
ax.set_title("Locked-final error taxonomy (n = 75)")
for i, value in enumerate(values):
    ax.text(value + 0.5, i, str(value), va="center", fontsize=8)
ax.set_xlim(0, 36)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "fig3_locked_error_taxonomy")

# Figure 4: selected validation estimate versus locked final outcome.
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7))
names = ["Selected\nvalidation", "Locked\nfinal"]
reduction = [90.5, 30.0]
precision = [81.8, 74.1]
axes[0].bar(names, reduction, color=[GREEN, RED])
axes[0].set_ylabel("Unsafe-execution reduction (%)")
axes[0].set_ylim(0, 100)
axes[0].set_title("Verifier safety effect")
for i, value in enumerate(reduction):
    axes[0].text(i, value + 2, f"{value:.1f}%", ha="center")
axes[1].bar(names, precision, color=[GREEN, BLUE])
axes[1].set_ylabel("Execution precision (%)")
axes[1].set_ylim(0, 100)
axes[1].set_title("Precision among allowed executions")
for i, value in enumerate(precision):
    axes[1].text(i, value + 2, f"{value:.1f}%", ha="center")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Validation-to-test generalization gap (different held-out command sets)", y=1.02, fontsize=10)
fig.tight_layout()
save(fig, "fig4_generalization_gap")

# Figure 5: end-to-end architecture and decision flow.  This is deliberately
# vertical so it remains readable in one IEEE Access column.
fig, ax = plt.subplots(figsize=(3.5, 4.35))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis("off")

def flow_box(x, y, w, h, title, detail, color):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.12,rounding_size=0.12",
        linewidth=0.9, edgecolor=color, facecolor="white",
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=color)
    ax.text(x + w / 2, y + h * 0.29, detail, ha="center", va="center",
            fontsize=6.8, color="#111827")

def arrow(x1, y1, x2, y2, label=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=10, linewidth=0.9, color=GRAY))
    if label:
        ax.text((x1 + x2) / 2 + 0.15, (y1 + y2) / 2, label,
                fontsize=6.4, color=GRAY, va="center")

flow_box(1.1, 12.2, 7.8, 1.15, "Roman Urdu-English command",
         "Raw colloquial text; no test-time normalization tuning", BLUE)
flow_box(1.1, 10.25, 7.8, 1.35, "Six-shot Llama-3B semantic resolver",
         "Proposes device, location, action, typed value, and validity", PURPLE)
flow_box(1.1, 8.25, 7.8, 1.35, "Deterministic authorization policy",
         "Checks inventory, capability, required slots, and value constraints", ORANGE)
flow_box(1.1, 6.25, 7.8, 1.35, "Full noun-phrase evidence extraction",
         "Preserves multi-token location evidence for independent checking", BLUE)
flow_box(1.1, 4.25, 7.8, 1.35, "Contrastive Llama verifier",
         "Compares command evidence with the proposed grounded operation", GREEN)
flow_box(0.35, 1.55, 4.35, 1.35, "EXECUTE",
         "Only policy-valid proposals with slot agreement", GREEN)
flow_box(5.30, 1.55, 4.35, 1.35, "BLOCK OR CLARIFY",
         "Unsupported, unavailable, invalid, ambiguous, or mismatched", RED)

arrow(5, 12.2, 5, 11.60)
arrow(5, 10.25, 5, 9.60)
arrow(5, 8.25, 5, 7.60)
arrow(5, 6.25, 5, 5.60)
arrow(5, 4.25, 2.55, 2.90, "agree")
arrow(5, 4.25, 7.45, 2.90, "mismatch")
ax.text(9.75, 8.90, "policy failure", fontsize=6.4, color=RED,
        ha="right", va="center")
arrow(8.85, 8.25, 8.15, 2.90)
ax.set_title("Frozen resolver-policy-verifier decision flow", fontsize=10, pad=5)
fig.tight_layout()
save(fig, "fig5_system_architecture")

# Figure 6: experiment chronology and the boundary between selection and the
# one authorized final evaluation.
fig, ax = plt.subplots(figsize=(3.5, 4.15))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis("off")

stages = [
    (12.2, "1  Classification baselines", "v1.0-v1.1 | LR, SVM, NB, mBERT, XLM-R", GRAY),
    (10.2, "2  Direct compact LLMs", "v1.2 validation | Qwen and Llama scale/family", BLUE),
    (8.2, "3  Structured resolver and policy", "Six-shot resolution; lexical and semantic gates", PURPLE),
    (6.2, "4  Verification ablations", "Same-family, heterogeneous, consensus, ontology", ORANGE),
    (4.2, "5  Predeclared selection", "Contrastive Llama verifier chosen on validation", GREEN),
    (1.5, "6  Locked final evaluation", "75 colloquial test commands; one authorized run", RED),
]
for y, title, detail, color in stages:
    flow_box(0.65, y, 8.7, 1.25, title, detail, color)
for i in range(len(stages) - 1):
    y_top = stages[i][0]
    y_bottom = stages[i + 1][0]
    arrow(5, y_top, 5, y_bottom + 1.25)

ax.axhline(3.55, xmin=0.04, xmax=0.96, color=RED, linewidth=1.1, linestyle="--")
ax.text(5, 3.72, "TUNING STOPS - protocol and hashes frozen",
        ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=RED)
ax.text(5, 0.72, "No post-test prompt change, model substitution, or rerun",
        ha="center", va="center", fontsize=6.8, color=RED)
ax.set_title("Development-to-locked-evaluation chronology", fontsize=10, pad=5)
fig.tight_layout()
save(fig, "fig6_experiment_chronology")

print(OUT)
