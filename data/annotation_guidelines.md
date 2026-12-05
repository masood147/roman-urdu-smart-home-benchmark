# Annotation and Quality Control Guidelines for Dataset v1.2

## Scope

These guidelines describe author construction and quality control for the 6,000-command
controlled synthetic benchmark. They are not a record of participant annotation or a
blinded inter-annotator agreement study.

## Annotation order

1. Read the command without consulting another surface variant.
2. Identify a device only when supported by the command.
3. Identify location and action only when linguistically supported.
4. Preserve an explicit parameter value without projecting it onto an allowed value.
5. Determine whether one executable interpretation exists.
6. Check inventory, capability, parameter type, and allowed range or values.
7. Assign final validity and expected response last.

## Validity classes

- `valid`: one sufficiently specified operation is supported; execute.
- `ambiguous`: essential information is absent or multiple interpretations remain;
  clarify.
- `unavailable_device`: the requested device or instance is not installed; reject.
- `unsupported_action`: the resolved device cannot perform the action; reject.
- `invalid_parameter`: a value is missing, malformed, disallowed, or out of range;
  reject.
- `malformed`: no coherent device-operation interpretation can be formed; reject.

Non-standard spelling alone is not ambiguity. A controlled variant retains the same
operation when its meaning remains sufficiently clear.

## Semantic groups and variation families

Each semantic group represents one underlying device, location, action, optional
parameter, and validity scenario. Its 12 variants preserve that operation while
changing only the intended surface family. All 12 variants remain in the same split.

The families are canonical, compact spelling, polite, Urdu lexical, English dominant,
reordered, courteous suffix, conversational request, modal question, discourse marker,
spoken emphasis, and split-specific colloquial paraphrase. A family label describes a
controlled construction and is not a claim about natural frequency.

## Quality-control procedure

For every row, the authors checked required fields, intelligibility, semantic-group
consistency, ontology and policy compatibility, and raw and normalized duplication.
Automated validation then checked the corpus and split boundaries. Rows accepted in
both decision columns passed two internal author checks; these checks were collaborative
rather than blinded or independent.

## Disagreement handling

Construction questions were resolved jointly against the frozen ontology and policy.
Material changes require a new dataset version, repeated integrity audit, and updated
hashes. No agreement coefficient is reported because the corpus was not independently
double annotated.

## External-validation rule

Future external commands must be collected or authored independently, frozen before
model inference, and labelled by at least two independent reviewers on a predefined
subset. Raw decisions, agreement, adjudication, exclusions, and provenance must be
reported separately from the present author-review flags.
