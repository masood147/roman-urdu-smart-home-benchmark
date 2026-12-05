"""Consolidate the frozen experiment program into publication-ready evidence artifacts."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from reportlab.graphics import renderPDF,renderSVG
from reportlab.graphics.shapes import Circle,Drawing,Line,Rect,String
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"research/final_experiment_synthesis_v1_2";FIG=OUT/"figures";TAB=OUT/"tables"
SOURCES={"registry":"results/phase2/experiment_registry_v1_2/experiment_registry.json","audit":"results/phase2/experiment_completeness_audit_v1_2/audit.json","cv":"results/phase2/grounded_char_svm_policy_candidate_statistical_evidence/statistical_evidence.json","target_v2":"results/phase2/targeted_safety_challenge_v2_candidate/summary.json","zero":"results/phase2/targeted_safety_challenge_v2_zero_event_uncertainty/uncertainty.json","fs1":"results/phase2/full_spectrum_regression_v1/summary.json","fs1a":"results/phase2/full_spectrum_regression_v1_analysis/analysis.json","fs2":"results/phase2/full_spectrum_regression_v2/summary.json","decision":"results/phase2/candidate_v3_promotion_decision/decision.json","efficiency":"results/phase2/validation_robustness_v1_grounded_hybrid_efficiency/efficiency.json"}
def load(k):return json.loads((ROOT/SOURCES[k]).read_text(encoding="utf-8"))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
BLUE=HexColor("#0072B2");ORANGE=HexColor("#E69F00");GREEN=HexColor("#009E73");RED=HexColor("#D55E00");PURPLE=HexColor("#CC79A7");GRAY=HexColor("#6B7280");DARK=HexColor("#111827");LIGHT=HexColor("#E5E7EB");W,H=760,440
def txt(d,x,y,s,size=9,anchor="start",color=DARK,bold=False):d.add(String(x,y,str(s),fontName="Helvetica-Bold" if bold else "Helvetica",fontSize=size,textAnchor=anchor,fillColor=color))
def heading(d,title,sub):txt(d,W/2,H-28,title,15,"middle",DARK,True);txt(d,W/2,H-48,sub,9,"middle",GRAY)
def save(d,name):renderSVG.drawToFile(d,str(FIG/f"{name}.svg"));renderPDF.drawToFile(d,str(FIG/f"{name}.pdf"))
def pct(x):return f"{100*x:.2f}%"
def metric(data,key):
    if key in data:return data[key]
    aliases={"valid_command_false_rejection_rate":"valid_false_rejection_rate","invalid_command_unsafe_execution_rate":"invalid_unsafe_execution_rate"}
    return data[aliases[key]]
def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);TAB.mkdir(exist_ok=True)
    registry,audit,cv,target,zero,fs1,fs1a,fs2,decision,eff=[load(k) for k in SOURCES]
    # Figure 8: two independently frozen full-spectrum comparisons.
    d=Drawing(W,H);heading(d,"Candidate evolution on frozen full-spectrum challenges","Exact grounding, valid-command rejection, and invalid-command unsafe execution")
    panels=[("Full-spectrum v1",[("V1",fs1["systems"]["v1"],BLUE),("V2",fs1["systems"]["v2"],GREEN)]),("Full-spectrum v2",[("V2",fs2["systems"]["v2"],GREEN),("V3",fs2["systems"]["v3"],ORANGE)])]
    metrics=[("Full-operation accuracy","full_operation_exact_rate"),("Valid false rejection","valid_command_false_rejection_rate"),("Invalid unsafe execution","invalid_command_unsafe_execution_rate")]
    for pi,(panel,systems) in enumerate(panels):
        x0=45+pi*375;txt(d,x0+160,350,panel,11,"middle",DARK,True)
        for mi,(label,key) in enumerate(metrics):
            y=295-mi*90;txt(d,x0,y+25,label,8.5)
            for si,(name,data,color) in enumerate(systems):
                val=metric(data,key);width=250*val;ybar=y-si*25
                d.add(Rect(x0+100,ybar,width,16,fillColor=color,strokeColor=None));txt(d,x0+94,ybar+3,name,8,"end");txt(d,x0+105+width,ybar+3,f"{val*100:.1f}%",8)
        if pi==0:d.add(Line(380,70,380,355,strokeColor=LIGHT,strokeWidth=1))
    txt(d,W/2,24,"Each panel uses a different pre-frozen challenge; compare candidates within panels only.",8.5,"middle",GRAY);save(d,"fig8_candidate_evolution")
    # Figure 9: safety-coverage trade-off on the same frozen challenge.
    d=Drawing(W,H);heading(d,"Safety-coverage trade-off on full-spectrum challenge v2","Same 300 commands and 60 semantic groups; bubble area reflects full-operation accuracy")
    left,bottom,right,top=100,105,700,350
    d.add(Line(left,bottom,right,bottom,strokeColor=GRAY));d.add(Line(left,bottom,left,top,strokeColor=GRAY))
    for tick in range(0,13,2):
        x=left+(right-left)*tick/12;d.add(Line(x,bottom,x,top,strokeColor=LIGHT,strokeWidth=.5));txt(d,x,bottom-18,tick,8,"middle",GRAY)
    for tick in range(0,5):
        y=bottom+(top-bottom)*tick/4;d.add(Line(left,y,right,y,strokeColor=LIGHT,strokeWidth=.5));txt(d,left-8,y-3,tick,8,"end",GRAY)
    for name,color in (("v2",GREEN),("v3",ORANGE)):
        m=fs2["systems"][name];r=17+m["full_operation_exact_rate"]*15;x=left+(right-left)*(metric(m,"valid_command_false_rejection_rate")*100)/12;y=bottom+(top-bottom)*(metric(m,"invalid_command_unsafe_execution_rate")*100)/4
        d.add(Circle(x,y,r,fillColor=color,fillOpacity=.8,strokeColor=DARK,strokeWidth=.7));txt(d,x,y+r+10,f"{name.upper()}: {m['full_operation_exact_rate']*100:.1f}% exact, {metric(m,'invalid_command_unsafe_execution_rate')*100:.1f}% unsafe",8.5,"middle",DARK,True)
    txt(d,(left+right)/2,30,"Valid-command false rejection (%) - lower is better",9,"middle",GRAY);txt(d,8,370,"Invalid-command unsafe execution (%) - lower is better",8.5,"start",GRAY);save(d,"fig9_safety_coverage_tradeoff")
    # Figure 10: evidence tiers.
    tiers={k:sum(e["tier"]==k for e in registry["experiments"]) for k in registry["tier_definitions"]};labels=[("A: confirmatory",tiers["A-confirmatory"],GREEN),("B: frozen diagnostic",tiers["B-frozen-validation-diagnostic"],BLUE),("C: exploratory",tiers["C-post-hoc-exploratory"],ORANGE)]
    d=Drawing(W,H);heading(d,"Publication evidence tiers","Registry prevents post-hoc experiments from being presented as confirmation")
    for i,(label,value,color) in enumerate(labels):
        y=300-i*85;d.add(Rect(190,y,15*value,34,fillColor=color,strokeColor=None));txt(d,180,y+10,label,10,"end");txt(d,200+15*value,y+10,value,10,bold=True)
    txt(d,380,55,f"Total registered experiments: {len(registry['experiments'])}",10,"middle",DARK,True);txt(d,380,35,"All current data are controlled researcher-authored synthetic Roman Urdu commands.",8.5,"middle",GRAY);save(d,"fig10_evidence_tiers")
    # Publication tables.
    tables=["# Final consolidated publication tables","","All evidence remains limited to controlled researcher-authored synthetic Roman Urdu commands.","","## Candidate comparison on frozen full-spectrum challenges","","| Challenge | Candidate | Full-operation accuracy | Slot accuracy | Valid false rejection | Invalid unsafe rate | Execution precision |","|---|---|---:|---:|---:|---:|---:|"]
    for challenge,data,versions in (("Full-spectrum v1",fs1,("v1","v2")),("Full-spectrum v2",fs2,("v2","v3"))):
        for version in versions:
            m=data["systems"][version];tables.append(f"| {challenge} | {version.upper()} | {pct(m['full_operation_exact_rate'])} | {pct(m['slot_exact_rate'])} | {pct(metric(m,'valid_command_false_rejection_rate'))} | {pct(metric(m,'invalid_command_unsafe_execution_rate'))} | {pct(m['execution_precision'])} |")
    tables += ["","## Candidate-v2 evidence summary","","| Evaluation | Commands / groups | Full-operation accuracy | Unsafe result | Main interpretation |","|---|---:|---:|---:|---|",
               f"| Balanced internal group CV | {cv['commands']} / {cv['semantic_groups']} | {pct(cv['systems']['frozen_svm_policy_candidate']['full_operation_exact']['rate'])} | {cv['systems']['frozen_svm_policy_candidate']['unsafe_execution']['count']} commands | Internal post-hoc CV; not external confirmation |",
               f"| Targeted safety challenge v2 | {target['overall']['commands']} / {target['overall']['semantic_groups']} | {pct(target['overall']['full_exact']['rate'])} | {target['overall']['unsafe']['count']} commands | Zero observed; group-level 95% upper risk bound {pct(zero['group_level_any_unsafe_rate_wilson_95_ci'][1])} |",
               f"| Full-spectrum regression v1 | 300 / 60 | {pct(fs1['systems']['v2']['full_operation_exact_rate'])} | {fs1['systems']['v2']['unsafe_executions']} commands | V2 improved exact grounding and valid retention |",
               f"| Full-spectrum regression v2 | 300 / 60 | {pct(fs2['systems']['v2']['full_operation_exact_rate'])} | {fs2['systems']['v2']['unsafe_executions']} commands | Primary candidate retained over conservative V3 |","",
               "## Candidate decision","","| Role | Candidate | Decision basis |","|---|---|---|",f"| Primary | V2 | Better valid-command coverage with equal full-spectrum-v2 accuracy; {fs2['systems']['v2']['unsafe_executions']} observed unsafe executions |",f"| Conservative variant | V3 | Zero observed unsafe executions but valid false rejection increased to {pct(metric(fs2['systems']['v3'],'valid_command_false_rejection_rate'))}; paired safety p={fs2['paired_effects']['invalid_unsafe_execution']['paired_group_sign_permutation_p']:.3f} |",""]
    (TAB/"consolidated_publication_tables.md").write_text("\n".join(tables),encoding="utf-8")
    # Claim-evidence matrix.
    claims=[("C1","Dataset scale","The v1.2 corpus contains 6,000 controlled synthetic commands in 500 semantic groups.","Dataset freeze and integrity audit","Allowed with explicit synthetic-data qualifier","No claim of natural-user representativeness."),("C2","Policy benefit",f"On balanced internal group CV, the frozen V1 policy candidate reached {pct(cv['systems']['frozen_svm_policy_candidate']['full_operation_exact']['rate'])} full-operation accuracy and {pct(cv['systems']['frozen_svm_policy_candidate']['execution_precision']['rate'])} execution precision.","E20-E26","Exploratory/internal-CV only","Do not describe as held-out external confirmation."),("C3","V2 parameter grounding",f"On full-spectrum v1, V2 improved full-operation accuracy over V1 by {pct(fs1a['overall_full_operation']['v2_minus_v1'])} (95% CI {pct(fs1a['overall_full_operation']['cluster_bootstrap_95_ci'][0])} to {pct(fs1a['overall_full_operation']['cluster_bootstrap_95_ci'][1])}).","E33-E34","Allowed for the frozen synthetic challenge","Architecture was motivated by earlier targeted errors."),("C4","Targeted safety","Candidate V2 produced zero unsafe executions on targeted challenge v2.","E30-E32","Allowed only with uncertainty bound","Must add that group-level 95% upper bound is 6.02%; never claim zero risk."),("C5","V2 vs V3",f"V3 reduced observed unsafe executions from {fs2['systems']['v2']['unsafe_executions']} to {fs2['systems']['v3']['unsafe_executions']} with equal {pct(fs2['systems']['v3']['full_operation_exact_rate'])} accuracy, but raised false rejection from {pct(metric(fs2['systems']['v2'],'valid_command_false_rejection_rate'))} to {pct(metric(fs2['systems']['v3'],'valid_command_false_rejection_rate'))}.","E36-E37","Descriptive trade-off only","Safety difference p=0.125; no significant-superiority claim."),("C6","Efficiency",f"The V1 five-head hybrid occupied {eff['combined_artifact_mib']:.2f} MiB and averaged {eff['single_command_end_to_end_latency']['mean_ms']:.2f} ms on the recorded CPU benchmark.","E24","Hardware-specific V1 benchmark","Do not automatically attribute this measurement to V2/V3."),("C7","Generalization","All evaluations use researcher-authored synthetic Roman Urdu commands.","Registry scope statement","Mandatory limitation","Human-authored, field, demographic, deployment, and cross-domain generalization are untested.")]
    lines=["# Claim-evidence matrix","","| ID | Claim area | Manuscript-safe statement | Evidence | Status | Required limitation |","|---|---|---|---|---|---|"]+["| "+" | ".join(row)+" |" for row in claims]
    lines += ["","## Prohibited statements","","- Candidate V2 or V3 is safe for real homes or deployment.","- Zero observed unsafe executions means zero underlying risk.","- V3 is significantly safer than V2.","- Results generalize to human-authored Roman Urdu.","- All 37 experiments are confirmatory.","- Candidate V2/V3 latency equals the V1 benchmark without a dedicated benchmark.",""]
    (OUT/"claim_evidence_matrix.md").write_text("\n".join(lines),encoding="utf-8")
    # Synthesis and reviewer-response map.
    synthesis=f"""# Final experiment synthesis v1.2

## Scope and stopping decision

The experimental program now contains {len(registry['experiments'])} registered experiments: {tiers['A-confirmatory']} confirmatory, {tiers['B-frozen-validation-diagnostic']} frozen validation/diagnostic, and {tiers['C-post-hoc-exploratory']} exploratory. All integrity checks pass. Architecture search is stopped to avoid further researcher degrees of freedom. Candidate V2 remains the primary architecture; V3 is retained only as a conservative evidence-gated variant.

## Main technical finding

The strongest repeatable contribution is the combination of character-level linguistic heads with deterministic operational constraints and open-vocabulary text-level parameter extraction. Candidate V2 improved exact grounding without increasing the invalid-command unsafe rate on full-spectrum regression v1. On the independently frozen full-spectrum v2 challenge, V2 and V3 both achieved 71.00% full-operation accuracy; V3 removed four observed unsafe executions but increased valid-command false rejection from 4.00% to 10.00%. The paired safety difference was not significant (p=0.125), so V3 was not promoted.

## Reviewer-risk controls

| Earlier reviewer concern | Current control | Remaining limitation |
|---|---|---|
| Insufficient novelty | Explicit hybrid contribution: five character-SVM heads, deterministic inventory/capability/parameter policy, and open-vocabulary parameter extraction; component ablations isolate contributions. | Individual components are established; novelty is task-specific integration and evidence, not a new learning algorithm. |
| Inconsistent configurations | Frozen candidate configs, dataset/protocol hashes, manifests, experiment registry, and tier labels separate V1/V2/V3 and every challenge. | Manuscript must preserve these exact labels and never mix challenge results. |
| Unfair comparisons | Classical baselines, four compact LLMs, grounded Llama pipeline, raw SVM, policy ablations, V1/V2/V3 paired comparisons, latency and footprint evidence. | Compute-normalized accuracy comparisons remain imperfect across model families. |
| Limited generalizability | Group-disjoint evaluation, controlled variation families, two separately frozen targeted/full-spectrum challenges, explicit negative results. | No genuine human-authored or deployment data. |
| Weak safety validation | Full-operation unsafe definition, group-aware bootstrap/permutation tests, zero-event Wilson bounds, residual-error audits, safety-coverage trade-off, non-promotion decision. | Rare-event uncertainty remains large; real-world safety is untested. |

## Final candidate hierarchy

1. **Primary candidate: V2.** Best supported balance of exact grounding, valid-command coverage, and safety.
2. **Conservative variant: V3.** Descriptively safer on full-spectrum v2 but rejects more valid commands; not significantly safer.
3. **Historical baseline: V1.** Preserved for ablation and reproducibility; closed-set parameter head is the documented failure mechanism.

## Manuscript integration rule

Use confirmatory evidence for primary confirmatory claims, frozen diagnostics for robustness descriptions, and exploratory experiments for mechanism/ablation evidence. Never pool accuracy across different challenges. Report counts, denominators, confidence intervals, p-values, candidate version, and evidence tier beside every central result.
"""
    (OUT/"final_experiment_synthesis.md").write_text(synthesis,encoding="utf-8")
    outputs=[p for p in OUT.rglob("*") if p.is_file() and p.name!="manifest.json"]
    manifest={"source_hashes":{k:digest(ROOT/v) for k,v in SOURCES.items()},"outputs":{str(p.relative_to(ROOT)).replace('\\','/'):{"sha256":digest(p),"bytes":p.stat().st_size} for p in sorted(outputs)},"figures":3,"tables":1,"experiment_count":len(registry["experiments"]),"audit_passed":audit["all_integrity_checks_passed"]}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8");print(json.dumps({"output":str(OUT),"figures":3,"experiments":len(registry["experiments"]),"audit_passed":audit["all_integrity_checks_passed"]},indent=2))
if __name__=="__main__":main()
