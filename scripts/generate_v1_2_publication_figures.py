"""Generate vector publication figures and consolidated result tables without matplotlib."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib.colors import HexColor, white


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/final_figures_v1_2"
TABLES = OUT / "tables"
OUT.mkdir(parents=True, exist_ok=True); TABLES.mkdir(parents=True, exist_ok=True)

BLUE = HexColor("#0072B2"); ORANGE = HexColor("#E69F00"); GREEN = HexColor("#009E73")
RED = HexColor("#D55E00"); PURPLE = HexColor("#CC79A7"); GRAY = HexColor("#6B7280")
DARK = HexColor("#111827"); LIGHT = HexColor("#E5E7EB"); PALE = HexColor("#F3F4F6")
W, H = 720, 420


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path): return json.loads((ROOT / path).read_text(encoding="utf-8"))
def txt(d, x, y, value, size=10, anchor="start", color=DARK, bold=False):
    d.add(String(x, y, str(value), fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size,
                 textAnchor=anchor, fillColor=color))
def title(d, value, subtitle=None):
    txt(d, 360, H - 28, value, 15, "middle", DARK, True)
    if subtitle: txt(d, 360, H - 47, subtitle, 9, "middle", GRAY)
def save(d, name):
    renderSVG.drawToFile(d, str(OUT / f"{name}.svg"))
    renderPDF.drawToFile(d, str(OUT / f"{name}.pdf"))
def axes(d, left=120, bottom=55, right=690, top=350, xmax=100, xlabel="Percent (%)"):
    d.add(Line(left, bottom, right, bottom, strokeColor=GRAY, strokeWidth=0.8))
    for tick in range(0, int(xmax) + 1, int(xmax / 5)):
        x = left + (right - left) * tick / xmax
        d.add(Line(x, bottom, x, top, strokeColor=LIGHT, strokeWidth=0.5))
        txt(d, x, bottom - 16, tick, 8, "middle", GRAY)
    txt(d, (left + right) / 2, 16, xlabel, 9, "middle", GRAY)
def horizontal_bars(d, labels, series, colors, left=190, bottom=55, right=690, top=350, xmax=100, suffix="%"):
    axes(d, left, bottom, right, top, xmax)
    n = len(labels); group_h = (top - bottom) / n; bar_h = min(15, group_h / (len(series) + 0.7))
    for i, label in enumerate(labels):
        cy = top - (i + 0.5) * group_h
        txt(d, left - 10, cy - 3, label, 8.5, "end", DARK)
        for j, (name, values) in enumerate(series.items()):
            y = cy + (len(series) - 1) * bar_h / 2 - j * bar_h
            value = values[i]; width = (right - left) * value / xmax
            d.add(Rect(left, y - bar_h * 0.36, width, bar_h * 0.72, fillColor=colors[j], strokeColor=None))
            txt(d, min(right - 2, left + width + 5), y - 3, f"{value:.1f}{suffix}", 7.5,
                "end" if left + width + 42 > right else "start", DARK)
    for j, name in enumerate(series):
        x = left + j * 150
        d.add(Rect(x, top + 18, 12, 8, fillColor=colors[j], strokeColor=None)); txt(d, x + 17, top + 18, name, 8, color=DARK)


# Figure 1: balanced classifier comparison.
balanced = load("results/phase2/validation_robustness_v1_class_balanced_metrics/balanced_metrics.json")["models"]
order = ["char_svm_standard_11", "char_tfidf_linear_svm", "word_tfidf_logreg", "qwen2.5-0.5b", "llama3.2-3b", "qwen2.5-3b", "llama3.2-1b"]
labels = ["Char-SVM (11 variants)", "Frozen Char-SVM", "Word logistic", "Qwen-0.5B", "Llama-3B", "Qwen-3B", "Llama-1B"]
d = Drawing(W, H); title(d, "Class-balanced classifier performance", "Same 450-command diagnostic; action+validity task")
horizontal_bars(d, labels, {"Joint accuracy": [balanced[m]["joint_accuracy"] * 100 for m in order],
                            "Validity macro-F1": [balanced[m]["validity"]["macro_f1"] * 100 for m in order]}, [BLUE, ORANGE])
save(d, "fig1_balanced_classifier_comparison")

# Figure 2: grounded accuracy/safety trade-off.
grounded = load("results/phase2/validation_robustness_v1_grounded_char_svm/summary.json")
llama = load("results/phase2/validation_robustness_v1_llama3b_fixed/metrics.json")
policy = load("results/phase2/validation_robustness_v1_grounded_svm_policy_sweep/policy_sweep.json")
names = ["Grounded Llama", "Raw grounded SVM", "SVM + policy"]
acc = [sum(v["full_operation_exact"] for v in json.loads((ROOT/"results/phase2/validation_robustness_v1_llama3b_fixed/replay.json").read_text())) / 4.5,
       grounded["overall"]["full_operation_exact_rate"] * 100,
       policy["variants"]["preserve_ambiguous_malformed_then_policy"]["full_operation_exact_rate"] * 100]
unsafe = [0, grounded["overall"]["unsafe_executions"], policy["variants"]["preserve_ambiguous_malformed_then_policy"]["unsafe_executions"]]
d = Drawing(W, H); title(d, "Grounded accuracy-safety operating points", "Full-operation exact match on the 450-command diagnostic")
left, bottom, right, top = 85, 65, 670, 345
d.add(Line(left, bottom, right, bottom, strokeColor=GRAY)); d.add(Line(left, bottom, left, top, strokeColor=GRAY))
for tick in range(0, 101, 20):
    y = bottom + (top - bottom) * tick / 100; d.add(Line(left, y, right, y, strokeColor=LIGHT, strokeWidth=.5)); txt(d, left-8, y-3, tick, 8, "end", GRAY)
for i, name in enumerate(names):
    x = left + 110 + i * 180; y = bottom + (top-bottom) * acc[i]/100
    color = [PURPLE, ORANGE, GREEN][i]; d.add(Circle(x, y, 9 + unsafe[i]*0.5, fillColor=color, strokeColor=DARK, strokeWidth=.6))
    txt(d, x, y + 18 + unsafe[i]*0.5, f"{name}\n{acc[i]:.1f}% | {unsafe[i]} unsafe", 9, "middle", DARK, True)
txt(d, 8, 365, "Full-operation accuracy (%)", 8.5, "start", GRAY); txt(d, 360, 25, "Bubble size encodes unsafe executions", 8.5, "middle", GRAY)
save(d, "fig2_grounded_accuracy_safety")

# Figure 3: robustness by controlled noise.
llama_cond = load("results/phase2/validation_robustness_v1_llama3b_fixed/metrics.json")["condition_metrics"]
svm_cond = grounded["by_condition"]
conditions = ["clean", "orthographic_compression", "token_segmentation", "colloquial_code_mix", "keyboard_typo", "combined_noise"]
condition_labels = ["Clean", "Orthographic", "Token joining", "Colloquial mix", "Keyboard typo", "Combined noise"]
d = Drawing(W, H); title(d, "Robustness under controlled Roman Urdu surface noise", "Strict full-operation accuracy")
horizontal_bars(d, condition_labels, {"Grounded Llama": [llama_cond[c]["full_operation_exact_rate"]*100 for c in conditions],
                                     "Grounded Char-SVM": [svm_cond[c]["full_operation_exact_rate"]*100 for c in conditions]}, [PURPLE, BLUE])
save(d, "fig3_noise_robustness")

# Figure 4: learning curve.
curve = load("results/phase2/validation_robustness_v1_char_svm_learning_curve/learning_curve.json")["aggregate"]
d = Drawing(W, H); title(d, "Character-SVM learning curve", "Semantic-group-stratified subsets; mean of three seeds")
left, bottom, right, top = 80, 65, 680, 345
d.add(Line(left,bottom,right,bottom,strokeColor=GRAY)); d.add(Line(left,bottom,left,top,strokeColor=GRAY))
for tick in range(50, 91, 10):
    y=bottom+(top-bottom)*(tick-50)/40; d.add(Line(left,y,right,y,strokeColor=LIGHT,strokeWidth=.5)); txt(d,left-8,y-3,tick,8,"end",GRAY)
xs=[]; ys=[]
for item in curve:
    x=left+(right-left)*(item["mean_train_commands"]-500)/(3850-500); y=bottom+(top-bottom)*(item["joint_accuracy_mean"]*100-50)/40
    xs.append(x);ys.append(y)
for i in range(len(xs)-1): d.add(Line(xs[i],ys[i],xs[i+1],ys[i+1],strokeColor=BLUE,strokeWidth=2))
for x,y,item in zip(xs,ys,curve):
    d.add(Circle(x,y,5,fillColor=BLUE,strokeColor=white)); txt(d,x,y+12,f"{item['joint_accuracy_mean']*100:.1f}%",8,"middle",DARK,True); txt(d,x,bottom-18,int(item["mean_train_commands"]),8,"middle",GRAY)
txt(d,360,20,"Training commands",9,"middle",GRAY); txt(d,8,365,"Joint accuracy (%)",8.5,"start",GRAY)
save(d, "fig4_learning_curve")

# Figure 5: policy component ablation.
components = load("results/phase2/grounded_char_svm_policy_component_ablation/component_ablation.json")["variants"]
comp_order = ["raw_svm", "inventory", "capability", "parameter", "inventory+capability", "inventory+parameter", "capability+parameter", "inventory+capability+parameter"]
comp_labels = ["Raw SVM", "Inventory", "Capability", "Parameter", "Inv. + cap.", "Inv. + param.", "Cap. + param.", "All three"]
d = Drawing(W,H); title(d,"Symbolic policy component ablation","Balanced five-fold out-of-fold predictions")
horizontal_bars(d, comp_labels, {"Full-operation accuracy": [components[k]["full_operation_exact_rate"]*100 for k in comp_order],
                                "Execution precision": [components[k]["execution_precision"]*100 for k in comp_order]}, [BLUE,GREEN])
save(d,"fig5_policy_component_ablation")

# Figure 6: latency on log scale.
eff = load("results/phase2/validation_robustness_v1_efficiency/efficiency.json")
hybrid_eff = load("results/phase2/validation_robustness_v1_grounded_hybrid_efficiency/efficiency.json")
systems=["5-head hybrid","Qwen-0.5B","Llama-1B","Qwen-3B","Llama-3B","Full Llama pipeline"]
lat=[hybrid_eff["single_command_end_to_end_latency"]["mean_ms"],eff["zero_shot_llms"]["qwen2.5-0.5b"]["request_latency"]["mean_ms"],eff["zero_shot_llms"]["llama3.2-1b"]["request_latency"]["mean_ms"],eff["zero_shot_llms"]["qwen2.5-3b"]["request_latency"]["mean_ms"],eff["zero_shot_llms"]["llama3.2-3b"]["request_latency"]["mean_ms"],eff["grounded_llama3b_pipeline"]["end_to_end_amortized_per_command"]["mean_ms"]]
import math
d=Drawing(W,H);title(d,"CPU inference latency (log scale)","Warm-cache hybrid vs sequential llama.cpp requests")
left,bottom,right,top=180,55,690,350; d.add(Line(left,bottom,right,bottom,strokeColor=GRAY))
for power in range(0,5):
    value=10**power;x=left+(right-left)*power/4;d.add(Line(x,bottom,x,top,strokeColor=LIGHT,strokeWidth=.5));txt(d,x,bottom-16,f"{value:g}",8,"middle",GRAY)
group=(top-bottom)/len(systems)
for i,(name,value) in enumerate(zip(systems,lat)):
    y=top-(i+.5)*group; width=(right-left)*math.log10(max(1,value))/4
    d.add(Rect(left,y-10,width,20,fillColor=GREEN if i==0 else PURPLE,strokeColor=None));txt(d,left-10,y-3,name,8.5,"end");txt(d,min(right-2,left+width+5),y-3,f"{value:.2f} ms",8,"end" if left+width+60>right else "start")
txt(d,435,18,"Mean latency (milliseconds, log10 scale)",9,"middle",GRAY);save(d,"fig6_efficiency")

# Figure 7: candidate architecture.
d=Drawing(W,H);title(d,"Frozen grounded Character-SVM policy candidate","Five linguistic heads with deterministic operational constraints")
def box(x,y,w,h,label,detail,color):
    d.add(Rect(x,y,w,h,rx=7,ry=7,fillColor=PALE,strokeColor=color,strokeWidth=1.4));txt(d,x+w/2,y+h*.62,label,10,"middle",color,True);txt(d,x+w/2,y+h*.28,detail,7.5,"middle",DARK)
def arrow(x1,y1,x2,y2):
    d.add(Line(x1,y1,x2,y2,strokeColor=GRAY,strokeWidth=1.2));d.add(Polygon([x2,y2,x2-7,y2+4,x2-7,y2-4],fillColor=GRAY,strokeColor=None))
box(25,285,145,55,"Roman Urdu command","raw controlled text",BLUE)
for i,(label,detail) in enumerate([("Device head","11 labels"),("Location head","10 rooms"),("Action head","18 actions"),("Parameter head","typed value"),("Validity head","6 classes")]): box(205,330-i*63,130,45,label,detail,PURPLE)
box(385,235,145,80,"Decision policy","inventory -> capability -> parameter",ORANGE)
txt(d,457.5,248,"preserve ambiguity/malformed",7.2,"middle",DARK)
box(570,260,125,55,"Grounded output","slots + final validity",GREEN)
arrow(170,312,205,312)
for i in range(5): arrow(335,352-i*63,385,275)
arrow(530,275,570,287)
txt(d,360,35,"3.36 MiB | 3.58 ms mean single-command latency | candidate v1 frozen",9,"middle",GRAY)
save(d,"fig7_candidate_architecture")

# Consolidated tables.
tables_md = ["# Consolidated publication tables", "", "All results use controlled researcher-authored synthetic Roman Urdu commands.", ""]
def add_table(title_text, headers, rows):
    tables_md.extend([f"## {title_text}", "", "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] + ["---:" for _ in headers[1:]]) + "|"])
    tables_md.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows); tables_md.append("")
add_table("Classifier comparison", ["Model","Joint accuracy","Validity macro-F1"],
          [[label,f"{balanced[m]['joint_accuracy']*100:.1f}%",f"{balanced[m]['validity']['macro_f1']*100:.1f}%"] for label,m in zip(labels,order)])
add_table("Grounded systems", ["System","Full-operation accuracy","Correct executions","Unsafe executions","Execution precision"],
          [["Grounded Llama","38.4%","93","0","100.0%"],["Raw grounded SVM","82.2%","220","23","90.5%"],["Exploratory SVM+policy","96.2%","258","3","98.9%"]])
add_table("Balanced five-fold CV", ["System","Full-operation accuracy","Correct executions","Unsafe executions","Execution precision"],
          [["Raw grounded SVM","86.2%","2,071","218","90.5%"],["SVM+policy","96.8%","2,269","48","97.9%"]])
add_table("Efficiency", ["System","Footprint","Mean latency"],
          [["Five-head SVM+policy","3.36 MiB","3.58 ms"],["Qwen-0.5B","468.64 MiB","518 ms"],["Llama-3B","1,925.83 MiB","2,180 ms"],["Full grounded Llama","1,925.83 MiB","9,190 ms"]])
(TABLES/"consolidated_publication_tables.md").write_text("\n".join(tables_md)+"\n",encoding="utf-8")

files=sorted([p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json"]);manifest={"files":{str(p.relative_to(ROOT)).replace('\\','/'):{"sha256":digest(p),"bytes":p.stat().st_size} for p in files},"figure_pairs":7,"table_files":1}
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"output":str(OUT),"figures":7,"vector_svg":7,"vector_pdf":7,"tables":1},indent=2))
