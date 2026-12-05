"""Prepare the curated main-paper and supplementary figure set."""
from __future__ import annotations
import hashlib,json,shutil
from pathlib import Path
from reportlab.graphics import renderPDF,renderSVG
from reportlab.graphics.shapes import Drawing,Line,Polygon,Rect,String
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"research/final_figure_set_v1_2";MAIN=OUT/"main_paper";SUPP=OUT/"supplementary"
OLD=ROOT/"research/final_figures_v1_2";NEW=ROOT/"research/final_experiment_synthesis_v1_2/figures"
BLUE=HexColor("#0072B2");ORANGE=HexColor("#E69F00");GREEN=HexColor("#009E73");PURPLE=HexColor("#CC79A7");GRAY=HexColor("#6B7280");DARK=HexColor("#111827");PALE=HexColor("#F3F4F6")
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def text(d,x,y,s,size=9,anchor="start",color=DARK,bold=False):d.add(String(x,y,str(s),fontName="Helvetica-Bold" if bold else "Helvetica",fontSize=size,textAnchor=anchor,fillColor=color))
def box(d,x,y,w,h,title,lines,color):
    d.add(Rect(x,y,w,h,rx=8,ry=8,fillColor=PALE,strokeColor=color,strokeWidth=1.5));text(d,x+w/2,y+h-24,title,10,"middle",color,True)
    for i,line in enumerate(lines):text(d,x+w/2,y+h-44-i*14,line,7.8,"middle",DARK)
def arrow(d,x1,y1,x2,y2):d.add(Line(x1,y1,x2,y2,strokeColor=GRAY,strokeWidth=1.2));d.add(Polygon([x2,y2,x2-7,y2+4,x2-7,y2-4],fillColor=GRAY,strokeColor=None))
def architecture():
    d=Drawing(760,440);text(d,380,412,"Primary Candidate V2: grounded Roman Urdu command understanding",15,"middle",DARK,True);text(d,380,392,"Frozen character-SVM heads plus open-vocabulary parameter extraction and deterministic operational policy",8.7,"middle",GRAY)
    box(d,25,190,130,75,"Command",["Roman Urdu-English","controlled text"],BLUE)
    box(d,205,260,215,95,"Frozen linguistic heads",["device - location - action","validity","character 3-5 gram SVMs"],PURPLE)
    box(d,205,85,215,95,"Parameter extractor",["signed numeric value or","mode token from raw text","open vocabulary"],GREEN)
    box(d,470,170,160,115,"Decision policy",["preserve ambiguity/malformed","inventory check","capability check","allowed-value check"],ORANGE)
    box(d,665,195,80,70,"Output",["slots +","validity"],GREEN)
    arrow(d,155,227,205,307);arrow(d,155,227,205,132);arrow(d,420,307,470,245);arrow(d,420,132,470,205);arrow(d,630,227,665,227)
    text(d,380,42,"Primary V2 excludes the closed-set parameter classifier; V3 evidence gating is reported only as a conservative variant.",8.5,"middle",GRAY)
    renderSVG.drawToFile(d,str(MAIN/"Fig02_primary_candidate_v2_architecture.svg"));renderPDF.drawToFile(d,str(MAIN/"Fig02_primary_candidate_v2_architecture.pdf"))
def copy_pair(source:Path,destination:Path):
    for suffix in (".svg",".pdf"):shutil.copy2(source.with_suffix(suffix),destination.with_suffix(suffix))
def main():
    MAIN.mkdir(parents=True,exist_ok=True);SUPP.mkdir(parents=True,exist_ok=True)
    selections=[(OLD/"fig1_balanced_classifier_comparison",MAIN/"Fig01_model_comparison"),(OLD/"fig2_grounded_accuracy_safety",MAIN/"Fig03_accuracy_safety_operating_points"),(OLD/"fig3_noise_robustness",MAIN/"Fig04_roman_urdu_noise_robustness"),(OLD/"fig5_policy_component_ablation",MAIN/"Fig05_policy_component_ablation"),(NEW/"fig8_candidate_evolution",MAIN/"Fig06_candidate_evolution"),(NEW/"fig9_safety_coverage_tradeoff",MAIN/"Fig07_safety_coverage_tradeoff"),(OLD/"fig4_learning_curve",SUPP/"FigS1_learning_curve"),(OLD/"fig6_efficiency",SUPP/"FigS2_efficiency")]
    for source,destination in selections:copy_pair(source,destination)
    architecture()
    captions="""# Final figure order and captions

## Main paper

**Fig. 1. Class-balanced model comparison.** Joint action-validity accuracy and validity macro-F1 on the same 450-command diagnostic for character-SVM, word-logistic, and four compact instruction-tuned language-model baselines. This is a classifier-level comparison and must not be described as grounded execution performance.

**Fig. 2. Primary Candidate V2 architecture.** Roman Urdu-English commands are processed by four frozen character-level SVM heads for device, location, action, and validity, while a deterministic open-vocabulary extractor reads numeric or mode parameters directly from the command. A symbolic policy then applies inventory, capability, and allowed-value constraints before producing grounded slots and final validity.

**Fig. 3. Grounded accuracy-safety operating points.** Full-operation exact accuracy and unsafe-execution counts on the 450-command validation diagnostic. Bubble size represents observed unsafe executions. The policy-enhanced point is exploratory and is not external confirmation.

**Fig. 4. Robustness under controlled Roman Urdu surface noise.** Full-operation accuracy under clean, orthographic compression, token joining, colloquial mixing, keyboard typos, and combined perturbations for grounded Llama and character-SVM systems.

**Fig. 5. Symbolic-policy component ablation.** Full-operation accuracy and execution precision after retaining individual or combined inventory, capability, and parameter constraints over balanced group-disjoint out-of-fold predictions.

**Fig. 6. Candidate evolution on frozen full-spectrum challenges.** Within-challenge comparisons show V1-to-V2 and V2-to-V3 changes in exact grounding, valid-command false rejection, and invalid-command unsafe execution. Values must be compared only within each panel because the panels use different frozen challenges.

**Fig. 7. Candidate V2-V3 safety-coverage trade-off.** On the same 300-command full-spectrum challenge v2, V3 removed four observed unsafe executions but increased valid-command false rejection from 4% to 10%; both candidates achieved 71% full-operation accuracy. The paired safety difference was not statistically significant.

## Supplementary material

**Fig. S1. Character-SVM learning curve.** Mean joint accuracy over three semantic-group-stratified subset seeds as training size increases from approximately 572 to 3,850 commands.

**Fig. S2. CPU inference efficiency.** Warm-cache latency comparison between the five-head hybrid and compact LLM baselines. Hardware-specific measurements must be reported with the recorded environment and must not be automatically attributed to Candidate V2 or V3.

## Excluded as a figure

The evidence-tier distribution is reported as a table rather than a main-paper figure: 2 confirmatory, 11 frozen validation/diagnostic, and 24 exploratory experiments.
"""
    (OUT/"figure_order_and_captions.md").write_text(captions,encoding="utf-8")
    files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="manifest.json");manifest={"main_figures":7,"supplementary_figures":2,"excluded_figure":"evidence-tier distribution (table only)","files":{str(p.relative_to(ROOT)).replace('\\','/'):{"sha256":digest(p),"bytes":p.stat().st_size} for p in files}}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8");print(json.dumps({"output":str(OUT),"main_figures":7,"supplementary_figures":2},indent=2))
if __name__=="__main__":main()
