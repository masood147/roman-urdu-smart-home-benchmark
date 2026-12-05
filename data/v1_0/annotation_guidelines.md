# Annotation guidelines — Dataset v1.0 draft

## General principles

- Annotate the meaning expressed by the command, not what a model predicts.
- Preserve the original command text exactly after privacy screening.
- Do not correct Roman Urdu spelling in `command_text`.
- Use the frozen Phase 2 virtual-home inventory and action policy.
- If a command permits more than one safe interpretation, label it `ambiguous` and expect `clarify`.
- Operational invalidity takes precedence over execution: unavailable device, unsupported action, invalid parameter, and malformed commands expect `reject`.

## Intent and slots

- `device_type`: generic device class explicitly or unambiguously expressed.
- `device_id`: exact configured device only when uniquely resolved.
- `location`: normalized controlled location, not the surface spelling.
- `action`: canonical simulator action.
- `parameter_name` and `parameter_value`: supplied parameter only; do not invent missing values.
- Use BIO token spans in a separate slot file when training sequence labellers.

## Validity labels

- `valid`: uniquely interpretable, configured, supported, and within parameter constraints.
- `ambiguous`: additional user information is required for one safe interpretation.
- `unavailable_device`: requested device type or exact device is absent/unavailable.
- `unsupported_action`: device exists but does not support the requested action.
- `invalid_parameter`: device/action is supported but the supplied parameter has an invalid type, range, or value.
- `malformed`: no stable device-action interpretation can be recovered from the text.

## Precedence

1. Privacy exclusion.
2. Malformed when no stable semantics exist.
3. Ambiguous when multiple plausible supported interpretations remain.
4. Unavailable device.
5. Unsupported action.
6. Invalid parameter.
7. Valid.

If two invalid labels appear applicable, annotate the earliest observable failure under the frozen simulator policy and explain the secondary issue in adjudication notes.

## Expected response

- `execute` for valid commands.
- `clarify` for ambiguous commands.
- `reject` for all other validity categories.

## Variation and code-mixing

Variation labels describe the observed surface form and may be multi-label in the detailed annotation layer: vowel omission, token joining, abbreviation, numeric word, phonetic spelling, location variant, politeness, code mixing, token deletion, or malformed noise.

Code-mixing:

- `roman_urdu_only`: no meaningful English lexical item beyond unavoidable proper device names.
- `roman_urdu_english`: both Roman Urdu and English contribute meaningful content.
- `english_dominant`: mostly English with a Roman Urdu marker or construction.

## Independent review

- Annotator 1 and Annotator 2 work independently from command text and approved policy only.
- Do not expose gold proposals, system outputs, validation errors, or other annotator decisions.
- Every disagreement receives documented adjudication.
- Excluded examples remain in an audit file but not in model data.

