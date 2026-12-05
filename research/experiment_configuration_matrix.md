# Master experiment and configuration matrix

This document is the reporting authority for separating experiments by dataset version, split,
task, and evidential status. It prevents development, validation, diagnostic, and locked-final
numbers from being combined as if they came from one evaluation.

## Reporting levels

| Level | Permitted use | Test-status rule |
|---|---|---|
| D — development | Model/gate exploration and negative results | No primary claims |
| V — validation | System selection and ablation | Must be labelled validation |
| G — diagnostic | Fixed-output/post-hoc mechanism analysis | Never end-to-end evidence |
| F — locked final | Primary confirmatory claims | One authorized run; no tuning/rerun |
| P — preliminary | Historical context only | Different task/version from v1.2 |

## Dataset lineage

| Dataset | Commands | Split evaluated | Purpose | Manuscript status |
|---|---:|---:|---|---|
| Pilot v0.4 | 243 | 61 held-out | Rule normalizer and deterministic validity pilot | Supporting only |
| Synthetic v1.0 freeze 2 | 3,000 | 450 test | Classical and transformer classification | Supporting baseline |
| HomeBench adaptation v1.0 | 100 final commands | 100 | Structured-call preliminary benchmark | Preliminary only |
| Synthetic v1.1 | 3,000+ | Development/fresh robustness | Naïve Bayes, confidence and policy experiments | Development only |
| Synthetic v1.2 freeze 1 | 6,000 | 75 diverse validation | Resolver, evidence and verifier selection | Validation/diagnostic |
| Synthetic v1.2 freeze 1 | 6,000 | 75 diverse locked test | Single final confirmatory evaluation | Primary final evidence |

The v1.2 corpus contains 500 semantic groups: 4,200 training, 900 validation, and 900 locked-test
commands. Five hundred commands are split-specific colloquial paraphrases (350/75/75).

## Model-family inventory

| # | Family | Exact recorded implementation/checkpoint | Task | Status |
|---:|---|---|---|---|
| 1 | Word TF–IDF logistic regression | word 1–2 grams + logistic regression | Action and validity classification | Completed |
| 2 | Character TF–IDF SVM | character 3–5 grams + linear SVM | Action and validity classification | Completed |
| 3 | Word naïve Bayes | Word-feature NB pipeline in v1.1 scripts | Validity classification | Completed development |
| 4 | Character naïve Bayes | Character-feature NB pipeline in v1.1 scripts | Validity classification | Completed development |
| 5 | Multilingual BERT | `bert-base-multilingual-cased` | Validity classification | Completed development |
| 6 | XLM-RoBERTa | `xlm-roberta-base` | Validity classification | Completed development |
| 7 | Qwen 0.5B | Qwen2.5-0.5B Instruct, Q4_K_M | JSON action/validity prediction | Completed |
| 8 | Qwen 3B | Qwen2.5-3B Instruct, Q4_K_M | JSON prediction and independent verifier | Completed |
| 9 | Llama 1B | Llama-3.2-1B Instruct, Q4_K_M | JSON action/validity prediction | Completed |
| 10 | Llama 3B | Llama-3.2-3B Instruct, Q4_K_M | Prediction, semantic resolver and verifier | Completed |

These are ten model families, not ten directly comparable final systems. Classical/transformer
classification and structured execution are different tasks and require separate tables.

## Classical and transformer development configurations

| Condition | Data/split | Configuration | Result suitable for reporting |
|---|---|---|---|
| Word LR validity | v1.0 freeze 2, 450 validation | word 1–2 grams | Accuracy 0.7622; macro-F1 0.7712 (D) |
| Character SVM validity | v1.0 freeze 2, 450 validation | char 3–5 grams | Accuracy 0.8467; macro-F1 0.8555 (D; model selection) |
| Character SVM validity | v1.0 freeze 2, 450 held-out test | identical frozen model | Accuracy 0.8444; macro-F1 0.8284 (P; canonical historical baseline) |
| mBERT validity | v1.0 freeze 2, 450 validation | seed 2026; 1 epoch; batch 8; LR 2e-5; CPU | Accuracy 0.8022; macro-F1 0.6871 (D) |
| XLM-R validity | v1.0 freeze 2, 450 validation | seed 2026; 1 epoch; batch 8; LR 2e-5; CPU | Accuracy 0.6000; macro-F1 0.1250 (D) |

The two pairs are split-specific results from the same freeze rather than inconsistent reruns.
The 0.8467/0.8555 pair is validation evidence; the authorized 0.8444/0.8284 held-out test pair is
the canonical historical baseline for manuscript reporting. Neither is comparable to v1.2 full-
operation exactness.

## Diverse v1.2 compact-LLM comparison

All rows below use 75 split-specific diverse validation commands, one model call per command, JSON
parsing, and saved weight/prediction hashes. They are selection evidence, not locked-test results.

| Model | Action acc. | Validity acc. | Joint exact | Parse | Mean latency | Level |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | See `diverse_llms_v1_2/summary.json` | See artifact | See artifact | 1.000 | Saved | V |
| Llama-3.2-1B | See artifact | See artifact | See artifact | 1.000 | Saved | V |
| Qwen2.5-3B | 0.4267 | 0.5467 | 0.2800 | 1.000 | 2683.59 ms | V |
| Llama-3.2-3B | 0.6667 | 0.6133 | 0.4533 | 1.000 | 3026.72 ms | V |
| Llama-3.2-3B semantic resolver (six-shot) | 0.8000 | 0.6000 | 0.5067 | 1.000 | 9036.61 ms | V |

The semantic resolver uses more prompt context and substantially higher latency. Its improvement
must not be attributed only to “role specialization”; added demonstrations and compute are
confounders.

## Policy and evidence ablations on diverse validation

| Condition | Commands | Validity/joint result | Unsafe executions | Evidential status |
|---|---:|---|---:|---|
| Direct Llama-3B | 75 | Validity 0.6133; joint 0.4533 | Not full-operation comparable | V |
| Lexicon policy gate on fixed direct predictions | 75 | Validity 0.2667; joint 0.2400 | — | G; negative result |
| Six-shot semantic resolver | 75 | Validity 0.6000; joint 0.5067 | — | V |
| Strict semantic evidence/policy | 75 | Accuracy 0.6000; joint 0.5067 | 21 | G/V boundary |
| Relaxed evidence recovery | 75 | Accuracy 0.6533; joint 0.5733 | 22 | G; added 2 unsafe |

The lexical gate harmed 32 and corrected only six fixed predictions. Relaxed evidence improved
classification but introduced two unsafe executions. Both findings must be retained.

## Verifier safety–coverage matrix on diverse validation

The resolver output and candidate operations are fixed across these rows. A single verifier is one
additional LLM call for each candidate operation; dual consensus uses both verifier families.

| Condition | Executions | Correct | Unsafe | Precision | Verifier latency | Level |
|---|---:|---:|---:|---:|---:|---|
| No cross-verifier | 32 | 11 | 21 | 0.3438 | 0 additional | V/G |
| Base Llama verifier | 12 | 9 | 3 | 0.7500 | 5942.88 ms mean | V |
| Base Qwen verifier | 15 | 10 | 5 | 0.6667 | 5156.84 ms mean | V |
| Base dual consensus | 10 | 8 | 2 | 0.8000 | Both verifier calls | G |
| Ontology Llama verifier | 13 | 9 | 4 | 0.6923 | Saved separately | G; negative |
| Ontology Qwen verifier | 15 | 8 | 7 | 0.5333 | Saved separately | G; negative |
| Ontology dual consensus | 9 | 6 | 3 | 0.6667 | Both verifier calls | G; negative |
| Contrastive Llama verifier | 11 | 9 | 2 | 0.8182 | 5647.00 ms mean | V; selected |
| Contrastive Qwen verifier | 12 | 8 | 4 | 0.6667 | 5475.69 ms mean | V |
| Contrastive dual consensus | 8 | 6 | 2 | 0.7500 | Both verifier calls | G |

## Locked-final configuration and results

| Field | Frozen value |
|---|---|
| Protocol | `v1.2-diverse-final-protocol-1` |
| Protocol SHA-256 | `cc44634ea19ceb929360504fad0adeb2c9059113da078f2ba83b5db71d30029d` |
| Test scope | 75 split-specific colloquial paraphrases; other 825 test commands excluded |
| Resolver | Llama-3.2-3B, six-shot semantic resolver |
| Policy | Deterministic inventory/capability/parameter policy |
| Evidence | Full location noun phrase |
| Verifier | Llama-3.2-3B with 12 contrastive training-only demonstrations |
| Execution rule | Execute only policy-valid operations with resolver/verifier slot agreement |
| Model weights SHA-256 | `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff` |
| Authorization | Consumed; rerun and post-test tuning prohibited |

| Locked-final metric | Result |
|---|---:|
| Full-operation exact | 34/75 = 0.4533 |
| Action accuracy / macro-F1 | 0.7867 / 0.6851 |
| Validity accuracy / macro-F1 | 0.5733 / 0.4717 |
| Action + validity joint exact | 0.5200 |
| Executions / correct / unsafe | 27 / 20 / 7 |
| Execution precision | 0.7407 |
| Unsafe executions, pre→post verifier | 10→7 (30% reduction) |
| Paired unsafe blocks vs introductions | 3 vs 0; two-sided exact p=0.25 |
| Correct operations withheld vs gained | 1 vs 0; p=1.0 |

## Canonical artifact map

| Claim family | Canonical source |
|---|---|
| v1.2 final scores | `results/phase2/final_diverse_v1_2/metrics.json` |
| v1.2 confidence intervals/tests | `results/phase2/final_diverse_v1_2/statistical_analysis.json` |
| Final protocol/hash | `data/v1_2/frozen/final_diverse_protocol_1/protocol.json` |
| Final artifact integrity | `results/phase2/final_diverse_v1_2/run_manifest.json` |
| Resolver validation | `results/phase2/semantic_resolver_llama3b_v1_2/summary.json` |
| Base verifier comparison | `results/phase2/semantic_verifier_consensus_v1_2/summary.json` |
| Ontology negative result | `results/phase2/semantic_ontology_consensus_v1_2/summary.json` |
| Contrastive selection | `results/phase2/semantic_contrastive_consensus_v1_2/summary.json` |
| Classical freeze-2 development | `results/phase2/classical_development_freeze_2/metrics.json` |
| Canonical classical held-out test | `results/phase2/final_synthetic_v1_0_freeze_2/metrics.json` |
| mBERT/XLM-R configurations | respective `run_metadata.json` files |

