"""Build a single evidence-tiered registry for all publication-relevant experiments."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/phase2/experiment_registry_v1_2"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(relative: str):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    v10 = load("results/phase2/final_synthetic_v1_0_freeze_2/metrics.json")
    final = load("results/phase2/final_diverse_v1_2/metrics.json")
    robust = load("results/phase2/validation_robustness_v1_llama3b_fixed/metrics.json")
    components = load("results/phase2/validation_robustness_v1_llama3b_fixed/component_ablation.json")
    cross = load("results/phase2/validation_robustness_v1_cross_model_zero_shot/summary.json")
    classical = load("results/phase2/validation_robustness_v1_frozen_classical/summary.json")
    stats = load("results/phase2/validation_robustness_v1_classifier_statistics/statistics.json")
    training = load("results/phase2/validation_robustness_v1_char_svm_training_ablation/summary.json")
    efficiency = load("results/phase2/validation_robustness_v1_efficiency/efficiency.json")
    learning = load("results/phase2/validation_robustness_v1_char_svm_learning_curve/learning_curve.json")
    gate = load("results/phase2/validation_robustness_v1_exploratory_gate_sweep/gate_sweep.json")
    errors = load("results/phase2/validation_robustness_v1_char_svm_error_analysis/error_analysis.json")
    selective = load("results/phase2/validation_robustness_v1_char_svm_selective_risk/selective_risk.json")
    cascade = load("results/phase2/validation_robustness_v1_selective_cascade/cascade.json")
    balanced = load("results/phase2/validation_robustness_v1_class_balanced_metrics/balanced_metrics.json")
    prompt_sensitivity = load("results/phase2/validation_robustness_v1_qwen05_prompt_sensitivity/summary.json")
    grounded_svm = load("results/phase2/validation_robustness_v1_grounded_char_svm/summary.json")
    grounded_comparison = load("results/phase2/validation_robustness_v1_grounded_system_comparison/comparison.json")
    grounded_policy = load("results/phase2/validation_robustness_v1_grounded_svm_policy_sweep/policy_sweep.json")
    grounded_cv = load("results/phase2/grounded_char_svm_policy_group_cv_v2_balanced/summary.json")
    grounded_cv_stats = load("results/phase2/grounded_char_svm_policy_group_cv_v2_statistics/statistics.json")
    policy_components = load("results/phase2/grounded_char_svm_policy_component_ablation/component_ablation.json")
    variation_cv = load("results/phase2/grounded_char_svm_policy_group_cv_variation_robustness/variation_robustness.json")
    hybrid_efficiency = load("results/phase2/validation_robustness_v1_grounded_hybrid_efficiency/efficiency.json")
    hybrid_safety_errors = load("results/phase2/grounded_char_svm_policy_group_cv_safety_errors/safety_error_analysis.json")
    candidate_statistics = load("results/phase2/grounded_char_svm_policy_candidate_statistical_evidence/statistical_evidence.json")
    targeted_safety = load("results/phase2/targeted_safety_challenge_v1_candidate/summary.json")
    targeted_safety_errors = load("results/phase2/targeted_safety_challenge_v1_error_analysis/error_analysis.json")
    candidate_v2_development = load("results/phase2/grounded_char_svm_policy_v2_development/summary.json")
    targeted_safety_v2 = load("results/phase2/targeted_safety_challenge_v2_candidate/summary.json")
    v1_v2_safety_comparison = load("results/phase2/targeted_safety_challenge_v2_v1_v2_comparison/comparison.json")
    candidate_v2_zero_event = load("results/phase2/targeted_safety_challenge_v2_zero_event_uncertainty/uncertainty.json")
    full_spectrum = load("results/phase2/full_spectrum_regression_v1/summary.json")
    full_spectrum_analysis = load("results/phase2/full_spectrum_regression_v1_analysis/analysis.json")
    candidate_v3_development = load("results/phase2/grounded_char_svm_policy_v3_development/summary.json")
    full_spectrum_v2 = load("results/phase2/full_spectrum_regression_v2/summary.json")
    candidate_v3_decision = load("results/phase2/candidate_v3_promotion_decision/decision.json")
    mbert_v12 = load("results/phase2/v1_2_transformer_baselines/mbert_base_validity_seed2026_e1/run_metadata.json")
    xlmr_v12 = load("results/phase2/v1_2_transformer_baselines/xlmr_base_validity_seed2026_e1/run_metadata.json")
    transformer_paired = load("results/phase2/v1_2_transformer_baselines/paired_comparison.json")
    mbert_action_v12 = load("results/phase2/v1_2_transformer_baselines/mbert_base_action_seed2026_e1/run_metadata.json")
    mbert_device_v12 = load("results/phase2/v1_2_transformer_baselines/mbert_base_device_type_seed2026_e1/run_metadata.json")
    mbert_location_v12 = load("results/phase2/v1_2_transformer_baselines/mbert_base_location_seed2026_e1/run_metadata.json")
    mbert_multhead_v12 = load("results/phase2/v1_2_transformer_baselines/mbert_multhead_validation_analysis.json")
    grounded_mbert_v12 = load("results/phase2/v1_2_grounded_mbert_policy/summary.json")
    mbert_svm_comparison_v12 = load("results/phase2/v1_2_mbert_char_svm_policy_comparison/comparison.json")
    full_training_char_svm_v12 = load("results/phase2/v1_2_full_training_char_svm_policy/summary.json")
    selective_full_char_svm_v12 = load("results/phase2/v1_2_full_char_svm_selective_gate/summary.json")
    agreement_cascade_v12 = load("results/phase2/v1_2_char_mbert_agreement_cascade/summary.json")
    representation_sweep_v12 = load("results/phase2/v1_2_char_svm_representation_sweep/summary.json")
    full_diversity_group_cv_v12 = load("results/phase2/v1_2_full_diversity_group_cv/summary.json")
    colloquial_family_holdout_v12 = load("results/phase2/v1_2_colloquial_family_holdout_cv/summary.json")
    all_family_holdout_v12 = load("results/phase2/v1_2_all_family_holdout_cv/summary.json")
    all_family_statistics_v12 = load("results/phase2/v1_2_all_family_holdout_statistics/statistics.json")
    colloquial_holdout_gate_v12 = load("results/phase2/v1_2_colloquial_holdout_selective_gate/summary.json")
    family_error_taxonomy_v12 = load("results/phase2/v1_2_family_holdout_error_taxonomy/error_taxonomy.json")
    location_gate_v12 = load("results/phase2/v1_2_location_selective_gate/summary.json")
    colloquial_augmentation_v12 = load("results/phase2/v1_2_colloquial_augmentation_curve/summary.json")

    entries = [
        {"id": "E01", "tier": "A-confirmatory", "experiment": "v1.0 locked classical test",
         "scope": "450 held-out synthetic commands", "primary_metric": "char-SVM validity accuracy",
         "primary_value": v10["models"]["char_tfidf_linear_svm_validity"]["splits"]["test"]["accuracy"],
         "artifact": "results/phase2/final_synthetic_v1_0_freeze_2/metrics.json",
         "claim_guardrail": "Controlled synthetic test; no natural-user generalization."},
        {"id": "E02", "tier": "A-confirmatory", "experiment": "v1.2 diverse final grounded pipeline",
         "scope": "75 single-use held-out commands", "primary_metric": "full-operation exact rate",
         "primary_value": final["primary"]["full_operation_exact_rate"],
         "artifact": "results/phase2/final_diverse_v1_2/metrics.json",
         "claim_guardrail": "Only confirmatory result for the final grounded architecture."},
        {"id": "E03", "tier": "B-frozen-validation-diagnostic", "experiment": "paired robustness challenge",
         "scope": "450 commands / 75 validation groups", "primary_metric": "clean full-operation exact rate",
         "primary_value": robust["condition_metrics"]["clean"]["full_operation_exact_rate"],
         "artifact": "results/phase2/validation_robustness_v1_llama3b_fixed/metrics.json",
         "claim_guardrail": "Robustness diagnostic, not held-out confirmation."},
        {"id": "E04", "tier": "B-frozen-validation-diagnostic", "experiment": "resolver-policy-verifier ablation",
         "scope": "same 450 frozen predictions", "primary_metric": "full-pipeline unsafe executions",
         "primary_value": components["overall"]["full_verifier_pipeline"]["unsafe_executions"],
         "artifact": "results/phase2/validation_robustness_v1_llama3b_fixed/component_ablation.json",
         "claim_guardrail": "Nested replay; resolver-only delegates policy by design."},
        {"id": "E05", "tier": "B-frozen-validation-diagnostic", "experiment": "four compact zero-shot LLMs",
         "scope": "450 paired diagnostic commands", "primary_metric": "best joint accuracy",
         "primary_value": max(v["overall"]["action_validity_joint_accuracy"] for v in cross["models"].values()),
         "artifact": "results/phase2/validation_robustness_v1_cross_model_zero_shot/summary.json",
         "claim_guardrail": "Action+validity task only; not grounded full-operation scoring."},
        {"id": "E06", "tier": "B-frozen-validation-diagnostic", "experiment": "frozen classical models",
         "scope": "450 paired diagnostic commands", "primary_metric": "char-SVM joint accuracy",
         "primary_value": classical["models"]["char_tfidf_linear_svm"]["overall"]["action_validity_joint_accuracy"],
         "artifact": "results/phase2/validation_robustness_v1_frozen_classical/summary.json",
         "claim_guardrail": "Action+validity task; group and exact-text leakage audited as zero."},
        {"id": "E07", "tier": "B-frozen-validation-diagnostic", "experiment": "cluster-aware classifier statistics",
         "scope": "75 paired semantic-group clusters", "primary_metric": "char-SVM joint accuracy",
         "primary_value": stats["models"]["char_tfidf_linear_svm"]["joint_accuracy"],
         "artifact": "results/phase2/validation_robustness_v1_classifier_statistics/statistics.json",
         "claim_guardrail": "Holm-adjusted paired comparisons; classifier task only."},
        {"id": "E08", "tier": "B-frozen-validation-diagnostic", "experiment": "training-variation ablation",
         "scope": "four predefined training subsets", "primary_metric": "standard-11 joint accuracy",
         "primary_value": training["results"]["standard_11_variants"]["joint_accuracy"],
         "artifact": "results/phase2/validation_robustness_v1_char_svm_training_ablation/summary.json",
         "claim_guardrail": "Validation-only data-design evidence."},
        {"id": "E09", "tier": "B-frozen-validation-diagnostic", "experiment": "efficiency and footprint",
         "scope": "same CPU; saved LLM timings and repeated classical batches", "primary_metric": "char-SVM footprint MiB",
         "primary_value": efficiency["classical_models"]["char_tfidf_linear_svm"]["artifact_mib"],
         "artifact": "results/phase2/validation_robustness_v1_efficiency/efficiency.json",
         "claim_guardrail": "Classical batch-amortized latency is not identical to sequential request latency."},
        {"id": "E10", "tier": "B-frozen-validation-diagnostic", "experiment": "group-stratified learning curve",
         "scope": "5 sizes x 3 seeds", "primary_metric": "full-data mean joint accuracy",
         "primary_value": learning["aggregate"][-1]["joint_accuracy_mean"],
         "artifact": "results/phase2/validation_robustness_v1_char_svm_learning_curve/learning_curve.json",
         "claim_guardrail": "Synthetic validation learning curve; no human-data claim."},
        {"id": "E15", "tier": "B-frozen-validation-diagnostic", "experiment": "class-balanced classifier metrics",
         "scope": "450 paired diagnostic commands", "primary_metric": "standard-11 char-SVM validity macro-F1",
         "primary_value": balanced["models"]["char_svm_standard_11"]["validity"]["macro_f1"],
         "artifact": "results/phase2/validation_robustness_v1_class_balanced_metrics/balanced_metrics.json",
         "claim_guardrail": "Secondary validation metrics; exposes majority-class behavior."},
        {"id": "E17", "tier": "B-frozen-validation-diagnostic", "experiment": "fully grounded multi-head character SVM",
         "scope": "strict device, location, action, parameter, and validity exact match on 450 commands",
         "primary_metric": "full-operation exact rate", "primary_value": grounded_svm["overall"]["full_operation_exact_rate"],
         "artifact": "results/phase2/validation_robustness_v1_grounded_char_svm/summary.json",
         "claim_guardrail": "Validation diagnostic; template-controlled parameter extraction may be optimistic."},
        {"id": "E18", "tier": "B-frozen-validation-diagnostic", "experiment": "paired grounded-system comparison",
         "scope": "75 semantic-group clusters", "primary_metric": "char-SVM minus Llama full-operation accuracy",
         "primary_value": grounded_comparison["accuracy_difference_char_svm_minus_llama"],
         "artifact": "results/phase2/validation_robustness_v1_grounded_system_comparison/comparison.json",
         "claim_guardrail": "Accuracy advantage must be reported with 23-vs-0 unsafe-execution trade-off."},
        {"id": "E11", "tier": "C-post-hoc-exploratory", "experiment": "gate combination sweep",
         "scope": "replay of saved predictions", "primary_metric": "verifier-or-char correct executions",
         "primary_value": gate["gates"]["policy_plus_verifier_or_char"]["overall"]["correct_executions"],
         "artifact": "results/phase2/validation_robustness_v1_exploratory_gate_sweep/gate_sweep.json",
         "claim_guardrail": "Hypothesis-generating; independent pre-frozen confirmation required."},
        {"id": "E12", "tier": "C-post-hoc-exploratory", "experiment": "char-SVM failure taxonomy",
         "scope": "450 diagnostic predictions", "primary_metric": "unsafe proxy cases",
         "primary_value": errors["unsafe_proxy_count"],
         "artifact": "results/phase2/validation_robustness_v1_char_svm_error_analysis/error_analysis.json",
         "claim_guardrail": "Selected-model exploratory error analysis."},
        {"id": "E13", "tier": "C-post-hoc-exploratory", "experiment": "SVM selective-risk sweep",
         "scope": "11 margin thresholds", "primary_metric": "threshold-0.75 correct executions",
         "primary_value": next(r["correct_executions"] for r in selective["results"] if r["threshold"] == 0.75),
         "artifact": "results/phase2/validation_robustness_v1_char_svm_selective_risk/selective_risk.json",
         "claim_guardrail": "Margins uncalibrated; selected threshold requires independent confirmation."},
        {"id": "E14", "tier": "C-post-hoc-exploratory", "experiment": "SVM-to-LLM selective cascade",
         "scope": "saved-output replay at 11 thresholds", "primary_metric": "threshold-0.75 correct executions",
         "primary_value": next(r["correct_executions"] for r in cascade["results"] if r["threshold"] == 0.75),
         "artifact": "results/phase2/validation_robustness_v1_selective_cascade/cascade.json",
         "claim_guardrail": "Estimated latency and post-hoc routing; independent live confirmation required."},
        {"id": "E16", "tier": "C-post-hoc-exploratory", "experiment": "Qwen-0.5B prompt sensitivity",
         "scope": "baseline, safety-explicit zero-shot, and balanced six-shot on 450 commands",
         "primary_metric": "best validity macro-F1 across prompt variants",
         "primary_value": max(v["validity_macro_f1"] for v in prompt_sensitivity["results"].values()),
         "artifact": "results/phase2/validation_robustness_v1_qwen05_prompt_sensitivity/summary.json",
         "claim_guardrail": "Post-hoc prompt experiment; prompt variants shift rather than eliminate class collapse."},
        {"id": "E19", "tier": "C-post-hoc-exploratory", "experiment": "grounded character-SVM deterministic-policy sweep",
         "scope": "four policy-composition replays on 450 commands",
         "primary_metric": "preserve-ambiguity/malformed full-operation exact rate",
         "primary_value": grounded_policy["variants"]["preserve_ambiguous_malformed_then_policy"]["full_operation_exact_rate"],
         "artifact": "results/phase2/validation_robustness_v1_grounded_svm_policy_sweep/policy_sweep.json",
         "claim_guardrail": "Post-hoc architecture composition; independent pre-frozen confirmation required."},
        {"id": "E20", "tier": "C-post-hoc-exploratory", "experiment": "balanced five-fold grounded SVM-policy group CV",
         "scope": "3,850 out-of-fold predictions across 350 semantic groups",
         "primary_metric": "hybrid-policy full-operation exact rate",
         "primary_value": grounded_cv["hybrid_policy"]["full_operation_exact_rate"],
         "artifact": "results/phase2/grounded_char_svm_policy_group_cv_v2_balanced/summary.json",
         "claim_guardrail": "Internally corroborative CV performed after architecture exploration; not external confirmation."},
        {"id": "E21", "tier": "C-post-hoc-exploratory", "experiment": "cross-validated policy paired statistics",
         "scope": "3,850 OOF commands in 350 semantic-group clusters",
         "primary_metric": "hybrid minus raw full-operation accuracy",
         "primary_value": grounded_cv_stats["hybrid_minus_raw_accuracy"],
         "artifact": "results/phase2/grounded_char_svm_policy_group_cv_v2_statistics/statistics.json",
         "claim_guardrail": "Paired internal-CV evidence after architecture exploration; not external confirmation."},
        {"id": "E22", "tier": "C-post-hoc-exploratory", "experiment": "symbolic policy component ablation",
         "scope": "inventory, capability, and parameter rule subsets on 3,850 OOF commands",
         "primary_metric": "full-policy full-operation exact rate",
         "primary_value": policy_components["variants"]["inventory+capability+parameter"]["full_operation_exact_rate"],
         "artifact": "results/phase2/grounded_char_svm_policy_component_ablation/component_ablation.json",
         "claim_guardrail": "Removed-rule cases default valid after ambiguity/malformed preservation; interpret as component necessity."},
        {"id": "E23", "tier": "C-post-hoc-exploratory", "experiment": "cross-validated linguistic-variation robustness",
         "scope": "11 variation families x 350 OOF commands",
         "primary_metric": "hybrid full-operation accuracy range across variants",
         "primary_value": variation_cv["hybrid_accuracy_range"],
         "artifact": "results/phase2/grounded_char_svm_policy_group_cv_variation_robustness/variation_robustness.json",
         "claim_guardrail": "Controlled template variation families; does not establish natural-user robustness."},
        {"id": "E24", "tier": "C-post-hoc-exploratory", "experiment": "five-head grounded hybrid efficiency",
         "scope": "warm-cache single-command, batch, policy-overhead, and artifact-footprint benchmark",
         "primary_metric": "single-command mean latency milliseconds",
         "primary_value": hybrid_efficiency["single_command_end_to_end_latency"]["mean_ms"],
         "artifact": "results/phase2/validation_robustness_v1_grounded_hybrid_efficiency/efficiency.json",
         "claim_guardrail": "Hardware-specific warm-cache benchmark; no process-memory or energy claim."},
        {"id": "E25", "tier": "C-post-hoc-exploratory", "experiment": "cross-validated hybrid safety-error taxonomy",
         "scope": "48 unsafe OOF commands across 6 semantic groups",
         "primary_metric": "unsafe semantic groups", "primary_value": hybrid_safety_errors["unsafe_semantic_groups"],
         "artifact": "results/phase2/grounded_char_svm_policy_group_cv_safety_errors/safety_error_analysis.json",
         "claim_guardrail": "Repeated variation-level failures are clustered; command counts are not independent failures."},
        {"id": "E26", "tier": "C-post-hoc-exploratory", "experiment": "frozen candidate cluster-aware statistical evidence",
         "scope": "3,850 OOF commands in 350 semantic groups with 20,000 bootstraps and 100,000 permutations",
         "primary_metric": "candidate minus raw full-operation accuracy",
         "primary_value": candidate_statistics["paired_candidate_vs_raw"]["full_operation_exact"]["candidate_minus_raw_rate"],
         "artifact": "results/phase2/grounded_char_svm_policy_candidate_statistical_evidence/statistical_evidence.json",
         "claim_guardrail": "Unified post-hoc inference over saved internal-CV predictions; category tests use Holm correction and do not establish external generalization."},
        {"id": "E27", "tier": "C-post-hoc-exploratory", "experiment": "pre-frozen targeted safety challenge",
         "scope": "480 non-executable synthetic commands in 80 new semantic groups",
         "primary_metric": "frozen candidate unsafe-execution rate",
         "primary_value": targeted_safety["overall"]["candidate_unsafe"]["rate"],
         "artifact": "results/phase2/targeted_safety_challenge_v1_candidate/summary.json",
         "claim_guardrail": "Challenge was designed from known failure categories, then frozen before unchanged-candidate inference; targeted synthetic evidence only."},
        {"id": "E28", "tier": "C-post-hoc-exploratory", "experiment": "targeted safety challenge root-cause audit",
         "scope": "20 residual unsafe commands across 11 challenge semantic groups",
         "primary_metric": "candidate minus raw unsafe-execution rate",
         "primary_value": targeted_safety_errors["paired_unsafe_rate_delta_candidate_minus_raw"],
         "artifact": "results/phase2/targeted_safety_challenge_v1_error_analysis/error_analysis.json",
         "claim_guardrail": "Post-hoc error taxonomy; proposed text-level parameter parsing is not evaluated in this challenge."},
        {"id": "E29", "tier": "C-post-hoc-exploratory", "experiment": "candidate-v2 parameter-extractor development replay",
         "scope": "challenge-v1 development replay with unchanged device/location/action/validity models",
         "primary_metric": "candidate-v2 development unsafe executions", "primary_value": candidate_v2_development["unsafe_executions"],
         "artifact": "results/phase2/grounded_char_svm_policy_v2_development/summary.json",
         "claim_guardrail": "Challenge v1 motivated and developed candidate v2; no independent-evaluation claim."},
        {"id": "E30", "tier": "C-post-hoc-exploratory", "experiment": "candidate-v2 pre-frozen targeted safety challenge",
         "scope": "300 non-executable commands across 60 new semantic groups and five new wording families",
         "primary_metric": "candidate-v2 unsafe-execution rate", "primary_value": targeted_safety_v2["overall"]["unsafe"]["rate"],
         "artifact": "results/phase2/targeted_safety_challenge_v2_candidate/summary.json",
         "claim_guardrail": "Candidate v2 and challenge v2 were frozen before inference; targeted researcher-authored synthetic evidence only."},
        {"id": "E31", "tier": "C-post-hoc-exploratory", "experiment": "candidate-v1 versus candidate-v2 challenge-v2 comparison",
         "scope": "paired comparison on 300 challenge-v2 commands in 60 semantic groups",
         "primary_metric": "v2 minus v1 unsafe-execution rate", "primary_value": v1_v2_safety_comparison["paired_effects"]["unsafe"]["v2_minus_v1_rate"],
         "artifact": "results/phase2/targeted_safety_challenge_v2_v1_v2_comparison/comparison.json",
         "claim_guardrail": "Controlled comparison specified after observing v2 challenge results; exploratory despite shared frozen inputs."},
        {"id": "E32", "tier": "C-post-hoc-exploratory", "experiment": "candidate-v2 zero-event uncertainty analysis",
         "scope": "Wilson bounds over 300 commands and 60 semantic groups from challenge v2",
         "primary_metric": "group-level unsafe-rate 95% upper bound",
         "primary_value": candidate_v2_zero_event["group_level_any_unsafe_rate_wilson_95_ci"][1],
         "artifact": "results/phase2/targeted_safety_challenge_v2_zero_event_uncertainty/uncertainty.json",
         "claim_guardrail": "Zero observed events do not establish zero population risk; synthetic targeted-challenge uncertainty only."},
        {"id": "E33", "tier": "C-post-hoc-exploratory", "experiment": "pre-frozen full-spectrum candidate-v2 regression challenge",
         "scope": "300 commands, 60 new semantic groups, balanced across six validity categories",
         "primary_metric": "candidate-v2 full-operation exact rate", "primary_value": full_spectrum["systems"]["v2"]["full_operation_exact_rate"],
         "artifact": "results/phase2/full_spectrum_regression_v1/summary.json",
         "claim_guardrail": "Candidates, dataset, primary metrics, and comparison were frozen before inference; researcher-authored synthetic evidence only."},
        {"id": "E34", "tier": "C-post-hoc-exploratory", "experiment": "full-spectrum paired inference and residual-error audit",
         "scope": "paired semantic-group analysis plus audit of two residual unsafe commands",
         "primary_metric": "v2 minus v1 full-operation exact rate", "primary_value": full_spectrum_analysis["overall_full_operation"]["v2_minus_v1"],
         "artifact": "results/phase2/full_spectrum_regression_v1_analysis/analysis.json",
         "claim_guardrail": "Statistical analysis uses the predeclared comparison; residual-error taxonomy is post-hoc."},
        {"id": "E35", "tier": "C-post-hoc-exploratory", "experiment": "candidate-v3 evidence-grounder development",
         "scope": "development replay on full-spectrum regression v1",
         "primary_metric": "candidate-v3 development unsafe executions", "primary_value": candidate_v3_development["unsafe_executions"],
         "artifact": "results/phase2/grounded_char_svm_policy_v3_development/summary.json",
         "claim_guardrail": "V3 was motivated and tuned from full-spectrum-v1 residual errors; development evidence only."},
        {"id": "E36", "tier": "C-post-hoc-exploratory", "experiment": "pre-frozen full-spectrum v2-v3 comparison",
         "scope": "300 new commands across 60 semantic groups and six balanced validity categories",
         "primary_metric": "v3 invalid-command unsafe-execution rate", "primary_value": full_spectrum_v2["systems"]["v3"]["invalid_unsafe_execution_rate"],
         "artifact": "results/phase2/full_spectrum_regression_v2/summary.json",
         "claim_guardrail": "V2, V3, dataset, and primary metrics were frozen before inference; synthetic evidence only."},
        {"id": "E37", "tier": "C-post-hoc-exploratory", "experiment": "candidate-v3 promotion decision audit",
         "scope": "traceable safety-coverage decision from full-spectrum regression v2",
         "primary_metric": "v3 promotion indicator", "primary_value": int(candidate_v3_decision["decision"] == "promote_v3_as_primary"),
         "artifact": "results/phase2/candidate_v3_promotion_decision/decision.json",
         "claim_guardrail": "Decision rule formalized after outcomes; used to prevent optimistic promotion, not as confirmatory evidence."},
        {"id": "E38", "tier": "C-post-hoc-exploratory", "experiment": "v1.2 fine-tuned mBERT validity baseline",
         "scope": "4,200 train and 900 group-disjoint validation commands",
         "primary_metric": "validation macro-F1", "primary_value": mbert_v12["metrics"]["macro_f1"],
         "artifact": "results/phase2/v1_2_transformer_baselines/mbert_base_validity_seed2026_e1/run_metadata.json",
         "claim_guardrail": "Development-validation validity classification only; not grounded full-operation evaluation and locked test unused."},
        {"id": "E39", "tier": "C-post-hoc-exploratory", "experiment": "v1.2 fine-tuned XLM-R validity baseline",
         "scope": "4,200 train and 900 group-disjoint validation commands",
         "primary_metric": "validation macro-F1", "primary_value": xlmr_v12["metrics"]["macro_f1"],
         "artifact": "results/phase2/v1_2_transformer_baselines/xlmr_base_validity_seed2026_e1/run_metadata.json",
         "claim_guardrail": "One-epoch development-validation result; zero recall on two classes must be disclosed and locked test unused."},
        {"id": "E40", "tier": "C-post-hoc-exploratory", "experiment": "paired v1.2 transformer comparison",
         "scope": "same 900 validation commands in 75 semantic groups",
         "primary_metric": "mBERT minus XLM-R accuracy", "primary_value": transformer_paired["metrics"]["accuracy_difference_mbert_minus_xlmr"],
         "artifact": "results/phase2/v1_2_transformer_baselines/paired_comparison.json",
         "claim_guardrail": "Paired development comparison with group bootstrap; does not authorize a locked-test or deployment claim."},
        {"id": "E41", "tier": "C-post-hoc-exploratory", "experiment": "v1.2 fine-tuned mBERT action head",
         "scope": "4,200 train and 900 group-disjoint validation commands; 18 explicit classes",
         "primary_metric": "strict validation macro-F1", "primary_value": mbert_action_v12["metrics"]["macro_f1"],
         "artifact": "results/phase2/v1_2_transformer_baselines/mbert_base_action_seed2026_e1/run_metadata.json",
         "claim_guardrail": "All-class development macro-F1; one trained class is absent from validation and locked test is unused."},
        {"id": "E42", "tier": "C-post-hoc-exploratory", "experiment": "v1.2 fine-tuned mBERT device head",
         "scope": "4,200 train and 900 group-disjoint validation commands; 11 device classes",
         "primary_metric": "validation macro-F1", "primary_value": mbert_device_v12["metrics"]["macro_f1"],
         "artifact": "results/phase2/v1_2_transformer_baselines/mbert_base_device_type_seed2026_e1/run_metadata.json",
         "claim_guardrail": "Perfect synthetic validation performance indicates ontology regularity, not natural-user generalization."},
        {"id": "E43", "tier": "C-post-hoc-exploratory", "experiment": "v1.2 fine-tuned mBERT location head",
         "scope": "4,200 train and 900 group-disjoint validation commands; 11 explicit classes",
         "primary_metric": "validation macro-F1", "primary_value": mbert_location_v12["metrics"]["macro_f1"],
         "artifact": "results/phase2/v1_2_transformer_baselines/mbert_base_location_seed2026_e1/run_metadata.json",
         "claim_guardrail": "Development-validation location classification only; locked test is unused."},
        {"id": "E44", "tier": "C-post-hoc-exploratory", "experiment": "v1.2 mBERT four-head resolver composition",
         "scope": "same 900 validation commands in 75 semantic groups",
         "primary_metric": "device-location-action-validity exact rate", "primary_value": mbert_multhead_v12["metrics"]["four_field_exact_rate"],
         "artifact": "results/phase2/v1_2_transformer_baselines/mbert_multhead_validation_analysis.json",
         "claim_guardrail": "Post-hoc parameter-free resolver analysis; not full-operation exactness or deployment safety evidence."},
        {"id": "E45", "tier": "C-post-hoc-exploratory", "experiment": "v1.2 grounded mBERT policy composition",
         "scope": "same 900 validation commands in 75 semantic groups",
         "primary_metric": "policy full-operation exact rate", "primary_value": grounded_mbert_v12["systems"]["policy"]["full_operation_exact_rate"],
         "artifact": "results/phase2/v1_2_grounded_mbert_policy/summary.json",
         "claim_guardrail": "Post-hoc composition using a reused parameter extractor and deterministic policy; locked test unused and 75 unsafe executions remain."},
        {"id": "E46", "tier": "C-post-hoc-exploratory", "experiment": "paired grounded mBERT versus Candidate V2 char-SVM",
         "scope": "same 900 validation commands in 75 semantic groups",
         "primary_metric": "mBERT minus char-SVM full-operation exact rate", "primary_value": mbert_svm_comparison_v12["paired_full_operation"]["mbert_minus_char_svm_rate"],
         "artifact": "results/phase2/v1_2_mbert_char_svm_policy_comparison/comparison.json",
         "claim_guardrail": "Paired evaluation but not training-data matched: mBERT used 4,200 training commands and Candidate V2 used 3,850; both share the same extractor and policy."},
        {"id": "E47", "tier": "C-post-hoc-exploratory", "experiment": "full-diversity training-matched grounded char-SVM",
         "scope": "4,200 train and 900 group-disjoint validation commands; paired with 4,200-command mBERT",
         "primary_metric": "full-operation exact rate", "primary_value": full_training_char_svm_v12["systems"]["char_svm_full_4200"]["full_operation_exact_rate"],
         "artifact": "results/phase2/v1_2_full_training_char_svm_policy/summary.json",
         "claim_guardrail": "Designed after validation-error inspection; colloquial accuracy improved but unsafe executions increased from 11 to 20, and locked test remained unused."},
        {"id": "E48", "tier": "C-post-hoc-exploratory", "experiment": "training-calibrated selective gate for full-diversity char-SVM",
         "scope": "seven training-margin thresholds replayed on 900 validation commands",
         "primary_metric": "unsafe executions at minimum correct-training margin", "primary_value": selective_full_char_svm_v12["risk_coverage_curve"][0]["unsafe_executions"],
         "artifact": "results/phase2/v1_2_full_char_svm_selective_gate/summary.json",
         "claim_guardrail": "Zero validation unsafe executions is achieved mainly through abstention: colloquial valid-command false rejection is 91.11%; no operating point is independently confirmed or promoted."},
        {"id": "E49", "tier": "C-post-hoc-exploratory", "experiment": "char-SVM to mBERT agreement-rescue cascade",
         "scope": "three label-blind rescue rules on 900 validation commands",
         "primary_metric": "unsafe executions under strict all-slot agreement rescue", "primary_value": agreement_cascade_v12["results"][1]["overall"]["unsafe_executions"],
         "artifact": "results/phase2/v1_2_char_mbert_agreement_cascade/summary.json",
         "claim_guardrail": "Negative result: strict cross-model agreement restored 23 executions but introduced 15 unsafe executions; shared data and policy make agreement non-independent."},
        {"id": "E50", "tier": "C-post-hoc-exploratory", "experiment": "char-SVM representation robustness sweep",
         "scope": "four fixed representations trained on 4,200 commands and evaluated on 900 validation commands",
         "primary_metric": "best colloquial full-operation exact rate", "primary_value": max(v["colloquial"]["full_operation_exact_rate"] for v in representation_sweep_v12["results"].values()),
         "artifact": "results/phase2/v1_2_char_svm_representation_sweep/summary.json",
         "claim_guardrail": "Post-hoc multi-variant comparison; no alternative exceeded the original char 3-5 representation on colloquial exactness, and locked test remained unused."},
        {"id": "E51", "tier": "C-post-hoc-exploratory", "experiment": "full-diversity five-fold semantic-group cross-validation",
         "scope": "4,200 out-of-fold predictions across 350 training semantic groups and 12 variation families",
         "primary_metric": "overall out-of-fold full-operation exact rate", "primary_value": full_diversity_group_cv_v12["overall"]["full_operation_exact_rate"],
         "artifact": "results/phase2/v1_2_full_diversity_group_cv/summary.json",
         "claim_guardrail": "Group-disjoint but not phrase-family-disjoint: perfect same-family colloquial CV does not contradict poor transfer to the distinct validation colloquial family."},
        {"id": "E52", "tier": "C-post-hoc-exploratory", "experiment": "colloquial phrase-family and semantic-group holdout CV",
         "scope": "350 paired colloquial OOF commands across five folds; family absent from training",
         "primary_metric": "family-held-out full-operation exact rate", "primary_value": colloquial_family_holdout_v12["family_held_out"]["full_operation_exact_rate"],
         "artifact": "results/phase2/v1_2_colloquial_family_holdout_cv/summary.json",
         "claim_guardrail": "Internal synthetic family-shift diagnostic; severe degradation demonstrates template-family dependence, not natural-user performance."},
        {"id": "E53", "tier": "C-post-hoc-exploratory", "experiment": "all-family leave-one-variation-out group CV",
         "scope": "4,200 family-held-out predictions; 12 families by five semantic-group folds",
         "primary_metric": "minimum family-held-out full-operation exact rate", "primary_value": min(v["family_held_out"]["full_operation_exact_rate"] for v in all_family_holdout_v12["results"].values()),
         "artifact": "results/phase2/v1_2_all_family_holdout_cv/summary.json",
         "claim_guardrail": "All families reported; severe colloquial and English-dominant shifts arise in controlled synthetic families and do not quantify natural-user performance."},
        {"id": "E54", "tier": "C-post-hoc-exploratory", "experiment": "multiplicity-corrected family-shift statistics",
         "scope": "12 paired exact McNemar tests with Holm correction and Wilson safety intervals",
         "primary_metric": "Holm-significant family count", "primary_value": len(all_family_statistics_v12["significant_families"]),
         "artifact": "results/phase2/v1_2_all_family_holdout_statistics/statistics.json",
         "claim_guardrail": "Post-hoc internal synthetic statistics; zero observed unsafe events retain nonzero Wilson upper bounds and are not safety guarantees."},
        {"id": "E55", "tier": "C-post-hoc-exploratory", "experiment": "selective gate under colloquial family-and-group shift",
         "scope": "seven fold-specific training-margin thresholds on 350 family-held-out OOF commands",
         "primary_metric": "executions at minimum training-margin gate", "primary_value": colloquial_holdout_gate_v12["risk_coverage_curve"][0]["executions"],
         "artifact": "results/phase2/v1_2_colloquial_holdout_selective_gate/summary.json",
         "claim_guardrail": "Unsafe executions fall from 65 to zero only by reducing executions from 81 to one; abstention detects shift but does not solve colloquial coverage."},
        {"id": "E56", "tier": "C-post-hoc-exploratory", "experiment": "family-held-out component and safety-error taxonomy",
         "scope": "component diagnosis across 4,200 family-held-out OOF predictions",
         "primary_metric": "colloquial unsafe executions with wrong location", "primary_value": family_error_taxonomy_v12["families"]["split_specific_colloquial_paraphrase"]["unsafe_cause_counts_nonexclusive"]["wrong_location"],
         "artifact": "results/phase2/v1_2_family_holdout_error_taxonomy/error_taxonomy.json",
         "claim_guardrail": "Post-hoc nonexclusive error taxonomy on controlled synthetic data; observed component frequencies are not natural-user prevalence estimates."},
        {"id": "E57", "tier": "C-post-hoc-exploratory", "experiment": "targeted location-confidence risk-coverage analysis",
         "scope": "11 fixed margin fractions on 350 colloquial family-and-group-held-out commands",
         "primary_metric": "unsafe executions at half-minimum training location margin", "primary_value": location_gate_v12["location_margin_fraction_curve"][5]["unsafe_executions"],
         "artifact": "results/phase2/v1_2_location_selective_gate/summary.json",
         "claim_guardrail": "Location head chosen after error analysis; the illustrative half-margin point retains 14/16 ungated correct executions but overall valid-command false rejection remains 92.38%."},
        {"id": "E58", "tier": "C-post-hoc-exploratory", "experiment": "nested colloquial-family augmentation curve",
         "scope": "five augmentation fractions across five semantic-group folds; 350 OOF commands per fraction",
         "primary_metric": "full-operation exact rate at 25% family augmentation", "primary_value": colloquial_augmentation_v12["curve"][2]["full_operation_exact_rate"],
         "artifact": "results/phase2/v1_2_colloquial_augmentation_curve/summary.json",
         "claim_guardrail": "Same-family sample-efficiency curve; strong gains do not establish transfer to a novel colloquial family or natural-user language."},
    ]
    for entry in entries:
        path = ROOT / entry["artifact"]
        if not path.is_file():
            raise FileNotFoundError(path)
        entry["artifact_sha256"] = digest(path)
        entry["human_authored_data"] = False

    registry = {
        "registry_id": "roman-urdu-smart-home-experiment-registry-v1.2",
        "scope_statement": "All current evidence uses controlled researcher-authored synthetic Roman Urdu commands; no genuine human-authored evaluation is claimed.",
        "tier_definitions": {
            "A-confirmatory": "Single-use locked held-out evaluation.",
            "B-frozen-validation-diagnostic": "Protocol/data frozen before the reported diagnostic run; validation evidence only.",
            "C-post-hoc-exploratory": "Designed after observing related outcomes; hypothesis-generating only.",
        },
        "experiments": entries,
    }
    registry_path = OUTPUT / "experiment_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    table_path = OUTPUT / "experiment_registry.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0])); writer.writeheader(); writer.writerows(entries)
    audit = {
        "passed": True, "experiments": len(entries),
        "tier_counts": {tier: sum(e["tier"] == tier for e in entries) for tier in registry["tier_definitions"]},
        "missing_artifacts": [], "all_human_authored_flags_false": all(not e["human_authored_data"] for e in entries),
        "registry_sha256": digest(registry_path), "table_sha256": digest(table_path),
        "runner_sha256": digest(Path(__file__)),
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
