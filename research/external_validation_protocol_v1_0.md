# Prospective External Validation Protocol v1.1

## Status

Prepared before receipt, annotation, or model inference on the circulated human-command
collection. No external result is claimed until quality control, annotation, and the
single-use evaluation are complete.

## Objective

Evaluate frozen Candidate V2 on Roman Urdu English commands created or collected
independently of the benchmark authors and controlled variation families.

## Governance

1. Freeze Candidate V2, ontology, normalization, extractor, policy, and evaluation
   code before receiving external command text.
2. Assign immutable command identifiers and preserve raw text.
3. Separate contributor names from command text immediately at intake. Model and
   annotation files retain only anonymous participant codes and approved metadata.
4. Record consent and institutional approval for participant commands.
5. Hash the command file and protocol before inference.

## Sampling target

Target 1,000 submitted commands from approximately 100 contributors, with ten assigned
scenario responses per contributor. The achieved sample is the number retained after
consent, privacy, duplication, and quality screening; the 1,000-row target must not be
reported as the achieved sample before screening. Retain participant clustering for
uncertainty analysis. Names are optional identifiers collected only with consent and
are excluded from every research/model file.

## Frozen systems and comparisons

The primary system is frozen Candidate V2 (character-SVM slot heads, open-vocabulary
parameter extraction, and deterministic policy). Predeclared comparators are the
full-diversity character-SVM policy system and the grounded mBERT policy system using
their existing saved artifacts. Compact LLM results may be reported only if every
included model is run under its already documented fixed prompt and decoding settings;
they are secondary comparisons and cannot change the primary system or endpoints.

No model may be retrained, prompt-tuned, threshold-tuned, or selected using human-test
outcomes. Any later human-data training experiment requires a new participant-disjoint
development/test protocol and cannot replace this zero-shot external evaluation.

## Independent annotation

Two independent non-author annotators separately label every retained command before any author adjudication;
a third author adjudicates disagreements. Their project roles must be disclosed, so
this is annotation independence from model predictions, not an external annotator
claim. Report per-field agreement, validity agreement, Cohen's kappa where applicable,
raw disagreements, adjudication, and exclusions. Annotators must not see model
predictions before submitting initial labels.

## Single-use evaluation

Hash and freeze the de-identified command file, final adjudicated labels, model
artifacts, configuration, and evaluation runner. Run all frozen systems once after
labels and exclusions are finalized. Primary outcomes are full-operation exactness,
execution precision, invalid-command unsafe rate, and valid-command false-rejection
rate. Secondary outcomes are validity macro-F1, slot-level exactness, clarification
performance, and per-scenario results. Report participant-cluster bootstrap 95%
intervals, paired system comparisons on identical commands, and every unsafe event
descriptively. Multiple secondary comparisons must be identified and corrected where
inferential p-values are reported.

## Claim rule

The study may support generalization only for its sampled population, interface,
ontology, and collection conditions. It cannot establish physical-deployment safety
without a separate device-level study.
