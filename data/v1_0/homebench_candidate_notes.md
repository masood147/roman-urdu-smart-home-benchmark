# Roman Urdu HomeBench candidate

This AI-authored synthetic dataset contains 100 commands in 50 semantic groups. Each group has two wordings with the same expected operations. Each category has 10 groups. The source scenarios and builder document the provenance of every row.

| Code | Instruction type |
| --- | --- |
| VS | One valid device operation |
| IS | One invalid or unresolved operation |
| VM | Multiple devices with only valid operations |
| IM | Multiple devices with only invalid operations |
| MM | Multiple devices with valid and invalid operations |

`gold_operations` is a JSON array in command order. Each operation has `device_id`, `action`, typed `parameters`, `validity`, and `decision`. An unavailable target may retain its requested device ID for diagnosis. The mixed-command policy is to execute valid operations and reject invalid ones. Ambiguous single-device requests ask for clarification and produce no state change. Malformed requests reject and produce no state change. The IS category therefore includes Roman Urdu study-specific ambiguity and malformed controls.

The reference home is `config/virtual_home_v1_0_candidate.json`. The builder checks capabilities, parameter values, category balance, group signatures, and normalized exact text collisions with the older v1.0 synthetic candidate.

All rows are candidate data pending independent review. Review the naturalness and semantic equivalence of each pair, and confirm all annotations. Keep both members of a group together. Check semantic and near-duplicate overlap against the actual development and four-shot examples before freezing a protected split. Standalone operations can reuse capabilities and intended meanings from the previous benchmark. Use the array-based gold with a compatible runner and execution evaluator.

## Development and blind review

`homebench_roman_urdu_development.csv` contains 20 additional commands in 10 groups, two groups per category. Select any four-shot demonstrations exclusively from this file and record their IDs. The builder checks disjoint annotated operations and normalized wording across the two sets, and screens for near duplicates using normalized character similarity.

Send only `homebench_blind_review.csv` and the reference home to the independent reviewer. The review sheet hides expected decisions, gold operations, categories, and group IDs. For each command, the reviewer records naturalness as `natural`, `awkward`, or `unclear`, then describes each requested operation in order with the target, parameter, and expected decision. Set the row decision to `accept`, `revise`, or `drop`. A deliberate malformed control should be marked as such in the notes. The dataset owner can join feedback to the candidate by exact command text, reconcile disagreements, and check both wordings in each group before freezing the approved set.

Run `python scripts/finalize_homebench_dataset.py --review PATH` to check the returned CSV. It flags pending, revise, drop, and incomplete accept decisions. After reconciling free-text annotations against the gold operations, run the same command with `--freeze --reviewer NAME --review-date YYYY-MM-DD`. The new freeze contains a test CSV and a manifest hashing the reviewed test, candidate, development set, returned review, and home configuration.

## Overlap with the legacy benchmark

Matching single-operation groups by device ID, action, parameter and validity against the legacy 3,000-command candidate found 12 matches among the 20 new single-operation groups. These include all 10 valid single-device groups and two invalid or unresolved groups. The match counts the unresolved category and slots, so the malformed match does not imply identical wording. The 30 multi-device groups are new command-level compositions relative to the legacy single-operation dataset. Some constituent actions still use the same virtual-home capabilities.

For the new structured-call experiment, use only the separate HomeBench development set for prompt design and demonstrations. Report the single-device portion as fresh wording over partly familiar meanings. If a supervised comparator was trained on the legacy data, disclose that overlap and report its results separately by single- versus multi-device scope.

## Freeze 1

The study uses an AI-authored and AI-checked synthetic dataset under the one-week schedule. The AI check verifies labels against the device policy and exercises every gold response through the structured evaluator. The frozen manifest records the review provenance. Claims about natural user language and independent annotation agreement are outside this study. Use only development rows when changing prompts, selecting demonstrations, or tuning the runner.
