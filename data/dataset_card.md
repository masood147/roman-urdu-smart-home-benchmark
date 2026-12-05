# Dataset Card for Roman Urdu English Smart Home Commands v1.2

## Summary

Dataset v1.2 is an author-developed controlled synthetic benchmark for complete
smart-home command interpretation. It contains 6,000 commands in 500 semantic groups.
Every group contains exactly 12 surface variants representing the same operation.

The fixed group-disjoint split contains 4,200 training commands from 350 groups,
900 validation commands from 75 groups, and 900 locked-test commands from 75 groups.
No semantic group crosses a split boundary.

## Provenance

The three authors jointly defined the ontology, semantic operations, validity classes,
variation families, and generation constraints; wrote and curated the commands; and
reviewed the final records for intelligibility, label consistency, duplicates, and
policy compatibility. OpenAI Codex provided limited drafting suggestions for
controlled surface forms under author review. The commands are not participant data,
scraped language, or naturally occurring user requests.

The `annotator_1_decision`, `annotator_2_decision`, and `adjudication_status` columns
record internal author quality-control decisions. They must not be interpreted as
blinded independent annotation or used to calculate inter-annotator agreement.

## Composition

- Commands: 6,000
- Semantic groups: 500
- Variants per group: 12
- Training: 4,200 commands / 350 groups
- Validation: 900 commands / 75 groups
- Locked test: 900 commands / 75 groups
- Valid: 3,600 commands
- Ambiguous: 480 commands
- Unavailable device: 480 commands
- Unsupported action: 480 commands
- Invalid parameter: 480 commands
- Malformed: 480 commands

The 12 balanced variation families are canonical, compact spelling, polite, Urdu
lexical, English dominant, reordered, courteous suffix, conversational request, modal
question, discourse marker, spoken emphasis, and split-specific colloquial paraphrase.
Each family contains 500 commands, one per semantic group.

## Labels and task

Each record includes command and semantic-group identifiers, command text, device,
location, action, optional parameter fields, validity, ambiguity type, expected
response, variation family, code-mixing category, provenance, and split. Full-operation
exactness requires device, location, action, normalized parameter, and final validity
to match.

## Integrity controls

Automated audits check unique identifiers, required fields, ontology and policy
compatibility, duplicate raw text, normalized-text collisions, operation consistency,
and semantic-group split isolation. Frozen datasets, protocols, results, and principal
artifacts are protected by SHA-256 manifests.

These controls establish internal consistency and declared isolation. They do not
prove ecological validity, natural-language prevalence, independent annotation
agreement, or deployment safety.

## Intended use

- Controlled comparison of Roman Urdu English command-understanding systems.
- Evaluation of complete grounded operations rather than only intent labels.
- Analysis of group isolation, construction-family shift, safety-oriented policy,
  abstention, and error mechanisms.
- Reproducible simulation and benchmark-methodology research.

## Out-of-scope use

- Claims about population-level Roman Urdu usage or demographic groups.
- Direct control of physical devices without additional validation.
- Surveillance, authentication, access control, or other high-stakes deployment.
- Treating synthetic family frequencies as natural-user language frequencies.
- Claiming that internal author review is independent annotation.

## Known limitations

The benchmark contains no genuine end-user commands, speakers, speech-recognition
errors, multi-turn dialogue, independently annotated field data, or physical-home
execution. Construction-family holdout results show that semantic-group isolation
alone can substantially overestimate linguistic generalization. The benchmark should
therefore be used as a controlled diagnostic resource, not as evidence of natural-user
or deployment performance.

## Release contents

The confidential review artifact contains command data, frozen split files, schema,
annotation and normalization documentation, configurations, scripts, principal saved
outputs, environment record, and file-level hashes. A public archive, license, and
persistent identifier are not claimed until an actual release exists.
