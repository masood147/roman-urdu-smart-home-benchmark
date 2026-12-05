# Candidate dataset schema: version 0.3.0

This is a review-stage schema for the inactive multi-device home. It does not replace the active v0.2 schema or authorize a final test run.

## Added fields

| Field | Meaning |
|---|---|
| `location` | Canonical configured location explicitly supported by the command. Empty when absent, unclear, conflicting, or not applicable. |
| `device_id` | Exact configured target when the command resolves to one device. Empty when unavailable, malformed, or ambiguous among multiple devices. |

All v0.2 fields retain their meanings. `device` continues to mean device type; it must not be repurposed as an exact device ID.

## Added ambiguity types

| Label | Definition |
|---|---|
| `multiple_matching_devices` | Device type and action are identifiable, but more than one configured device matches and the command lacks enough location information to choose safely. |
| `conflicting_locations` | The command supplies two or more incompatible location references and no unique safe target can be selected. |

## Resolution requirements

- Execution requires one exact `device_id`.
- A type-only light or fan reference is ambiguous in the candidate home because each type has two devices.
- A unique type such as the smart plug or curtain may still resolve without an explicit location.
- A location is recorded only when the command text supports it; it is never inferred from dataset defaults.
- An unavailable device type has no `device_id`, even if its requested location is recognizable.

## Decision precedence

Rows are annotated in this order:

1. Determine whether device type, action, and required parameter expression are linguistically identifiable.
2. Resolve the reference against device type and explicit location.
3. If zero configured devices match, label unavailable device or location/device mismatch according to the approved policy.
4. If multiple devices match, label `ambiguous/multiple_matching_devices` and request clarification.
5. Only after a unique device is resolved, evaluate action support and parameter type/range.
6. Execute only a valid, uniquely resolved request.

This precedence means that a generic command such as a fan speed request cannot be labelled solely `invalid_parameter` under a two-fan home: the system must first know which fan is intended. Explicitly located counterparts are required to test invalid parameters independently.

## Expected-state policy

- `expected_state` remains a JSON state delta, not a complete home snapshot.
- Only valid, uniquely resolved commands may have a non-empty expected state.
- Ambiguous and rejected rows must use `{}`.

## Versioning policy

- Existing v0.2 rows and labels remain immutable.
- A v0.3 build must write new active artifacts only after review and must preserve a frozen v0.2 snapshot.
- Changed semantics require a new dataset version even if command text and command IDs are retained.
- New location-aware surface variants must remain in the same semantic group only when their exact target and gold outcome are identical. Otherwise they need a new group.

