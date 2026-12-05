# Dataset card — pilot v0.4 candidate

## Status

Frozen inactive candidate. It does not replace the active v0.2 dataset and does not authorize a held-out experiment.

## Construction

v0.4 preserves all 219 v0.3 rows and adds the previously audited 24-command rejection-coverage design as eight new test-only semantic groups. The resulting candidate contains 243 commands in 76 group-safe semantic groups: 138 train, 44 validation, and 61 test commands.

## Coverage change

The added groups raise each thin rejection category from one to three independent test semantic groups:

- unavailable device: 3 test groups;
- unsupported action: 3 test groups;
- invalid parameter: 3 test groups;
- malformed: 3 test groups.

Valid and ambiguous test coverage remains unchanged at three and four groups respectively.

## Provenance and limitations

- All commands are manually authored synthetic research data.
- The eight added groups were designed from simulator policy and coverage gaps, not system predictions.
- Surface-template overlap remains a documented limitation of the controlled grammar.
- This revision does not create an independent annotation claim.
- Gold labels remain author-proposed until verified by the researcher or a genuine reviewer.
- The held-out test split has not been processed by C1, C2, C3, the runner, evaluator, or error-analysis pipeline.

## Activation gates

1. Verify all 24 added rows against the controlled vocabulary and simulator policy.
2. Validate exact-command, semantic-signature, lineage, and template leakage.
3. Freeze the complete v0.4 artifact set and record hashes.
4. Record explicit candidate activation approval.
5. Separately authorize exactly one held-out experiment after the freeze.

## Freeze record

The reproducibility freeze is recorded in `freeze_manifest_v0_4_candidate.json`. Hashing and static validation do not process command text through any model. Candidate activation and final experiment authorization remain separate false flags.

