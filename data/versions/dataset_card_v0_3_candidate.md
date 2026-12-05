# Dataset card: pilot-0.3.0-candidate

This inactive candidate contains 219 manually authored synthetic commands in 68 semantic variation groups for the versioned multi-device home. It is intended to extend controlled evaluation with genuine location/reference ambiguity. It is not real-user data, is not active, and has not completed independent human annotation review.

The candidate preserves 120 v0.2 source rows as versioned records, re-annotating 69 rows whose generic light/fan references become ambiguous under the two-light/two-fan home. It adds 99 frozen planned commands in 33 new groups. Direct group, exact-command, and source-lineage leakage checks pass; controlled surface templates still overlap across splits and limit claims to the bounded grammar.

See `dataset_profile_v0_3_candidate.json`, `split_manifest_v0_3_candidate.json`, `dataset_build_report_v0_3.md`, and `annotation_review_v0_3.csv`. No C1/C2/C3 experiment may use this candidate until review and activation are explicitly approved.
