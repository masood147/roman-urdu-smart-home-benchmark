# Candidate annotation guidelines: multi-device pilot v0.3

## Annotation unit

Annotate one command independently against the candidate multi-device home. Do not consult another variant while deciding what the text itself supports.

## Annotation procedure

1. Record the device type only when identifiable from the text.
2. Record a canonical location only when explicitly expressed.
3. Find configured devices matching both supported type and location evidence.
4. Record `device_id` only when exactly one configured device remains.
5. If several devices remain, assign `validity=ambiguous`, `ambiguity_type=multiple_matching_devices`, `expected_response=clarify`, and empty `device_id`/`expected_state`.
6. If locations conflict, assign `ambiguity_type=conflicting_locations` and clarify.
7. Check action support and parameter constraints only after unique resolution.
8. Assign state delta last.

## Examples

| Command | Device | Location | Device ID | Outcome | Reason |
|---|---|---|---|---|---|
| `light on kar do` | light | empty | empty | clarify | Two lights match. |
| `living room light on kar do` | light | living_room | living_room_light | execute | Unique type/location match. |
| `bedroom ki light on kar do` | light | bedroom | bedroom_light | execute | Unique type/location match. |
| `fan speed 5 kar do` | fan | empty | empty | clarify | Resolve the fan before validating its speed. |
| `bedroom fan speed 5 kar do` | fan | bedroom | bedroom_fan | reject | Unique fan; parameter is outside range. |
| `living room bedroom light on kar do` | light | empty | empty | clarify | Conflicting locations. |
| `kitchen plug on kar do` | smart_plug | kitchen | kitchen_plug | execute | Unique configured plug. |

These examples define annotation behavior; they are not automatically dataset rows and must not be counted as collected user data.

## Disagreement handling

Annotation disagreements must be recorded before changing labels. The reviewer should identify whether disagreement concerns linguistic evidence, location canonicalization, reference resolution, capability validation, or parameter validation. Material policy changes require a new candidate revision.

## Leakage safeguards

- Develop schema and training examples before authoring or inspecting final test groups.
- Keep surface variants of the same exact target/outcome in one split.
- Do not derive normalization rules from future v0.3 test examples.
- Do not use gold location or device ID during inference.

