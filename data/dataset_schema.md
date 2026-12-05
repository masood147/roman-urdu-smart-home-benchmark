# Pilot dataset schema (version 0.2.0)

One row represents one command presented to a future command processor. Empty CSV cells represent fields that are not applicable; they are not guessed during evaluation.

| Field | Meaning |
|---|---|
| `command_id` | Unique stable identifier, e.g. `cmd_001`. |
| `command_text` | Original command exactly as authored. |
| `canonical_intent` | Gold semantic intent (`turn_on`, `turn_off`, `set_brightness`, `set_speed`, `open`, `close`, `ambiguous`, or `invalid`). |
| `device` | Intended device type, including an unavailable type when identifiable. Empty only when it cannot be determined. |
| `action` | Canonical requested action when identifiable. |
| `parameter_name` | Canonical parameter name when applicable. |
| `parameter_value` | Requested value in canonical form; numeric values use decimal text. |
| `validity` | Controlled outcome class: `valid`, `ambiguous`, `unavailable_device`, `unsupported_action`, `invalid_parameter`, or `malformed`. |
| `ambiguity_type` | `none`, `missing_action`, `unclear_action`, `missing_device`, or `missing_parameter`. |
| `expected_response` | Response policy: `execute`, `clarify`, or `reject`. |
| `expected_state` | JSON object describing only the expected state change; `{}` when no execution is allowed. |
| `variation_group_id` | Canonical-command group used to keep variants in one split. |
| `variation_type` | Controlled surface-form category: `canonical`, `word_join`, `vowel_omission`, `lexical_variant`, `paraphrase`, `code_mixed`, `politeness`, `numeric_word`, `token_deletion`, `vague_verb`, `malformed_noise`, or `abbreviation`. |
| `source_type` | Provenance; Phase 1 uses `synthetic_manual` only. |
| `split` | `train`, `validation`, or `test`. All members of a variation group must share it. |

The CSV is UTF-8. The schema deliberately separates linguistic gold fields from validity labels. Later processors must infer outputs from command text and configuration, never retrieve these labels. `variation_type` supports per-category analysis and does not authorize the processor to look up an answer.

