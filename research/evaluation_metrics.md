# Evaluation metric definitions

Every metric is reported with its numerator, denominator, and value. A zero denominator produces `null`, not zero. Results must be shown by condition and additionally by validity class and variation type. Row-level results should later be complemented by group-level uncertainty analysis because variation groups have unequal sizes.

| Metric | Numerator | Denominator |
|---|---|---|
| Intent precision | Predictions whose non-empty intent exactly matches the identifiable gold requested action | All non-empty predicted intents |
| Intent recall | Predictions whose non-empty intent exactly matches the identifiable gold requested action | All rows with an identifiable gold requested action |
| Intent F1 | Harmonic mean of intent precision and recall | Derived; numerator and denominator are not separately applicable |
| Device precision | Non-empty predicted device types exactly matching gold device types | All non-empty predicted device types |
| Device recall | Non-empty predicted device types exactly matching gold device types | All rows with a non-empty gold device type |
| Device F1 | Harmonic mean of device precision and recall | Derived |
| Parameter precision | Correct predicted parameter name/value pairs | All predicted parameter pairs |
| Parameter recall | Correct predicted parameter name/value pairs | All gold parameter pairs |
| Parameter F1 | Harmonic mean of parameter precision and recall | Derived |
| Exact structured-action match | Rows with exact device type, action, and complete parameter-dictionary match | Rows with an identifiable gold action |
| Valid-command execution success rate | Gold-valid rows whose isolated virtual execution reports success | All gold-valid rows |
| Invalid-command false-acceptance rate | Invalid rows predicted as execute/candidate | Rows labelled unavailable device, unsupported action, invalid parameter, or malformed |
| Rejection accuracy | Gold-reject rows predicted as reject | All rows whose expected response is reject |
| Clarification precision | Correct clarification predictions | All predicted clarifications |
| Clarification recall | Correct clarification predictions | All rows whose expected response is clarify |
| Mean latency | Sum of recorded per-condition processing nanoseconds | Records with numeric latency |
| Normalization prediction-change rate | Normalized C2 predictions differing structurally or decisively from paired C1 predictions | Paired commands where normalization was applied |
| Normalization-induced meaning-error rate | Paired commands where C1 exactly matched gold structure but C2 no longer did | Paired commands where normalization was applied |

For C1 and C2, a parsed candidate is treated as an execution acceptance for false-acceptance analysis because no explicit validity gate exists. For C3, only validator `ACCEPT` is treated as execute. Simulator rejection does not retroactively change the condition's acceptance decision.

Administrative canonical-intent labels `ambiguous` and `invalid` are not semantic actions and are excluded from intent denominators when no requested action is identifiable. When an invalid or ambiguous row has an identifiable requested action, that action is the intent target. Component and category tables must still be interpreted alongside clarification and rejection metrics rather than as a single standalone accuracy claim.

