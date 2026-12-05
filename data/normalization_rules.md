# Normalization rules: pilot-0.2-train-v1

## Scope and provenance

These deterministic rules support the C2 and C3 preprocessing condition for the Roman Urdu–English smart-home study. The inventory was justified only from controlled phenomena present in the `train` split of `pilot-0.2.0`. The normalizer does not load the dataset at runtime, consult gold labels, check device validity, or execute commands.

The rules are deliberately conservative. They repair selected surface forms while preserving device names, action vocabulary, technical terms, numeric digits, and ambiguous meanings. Every applied transformation is recorded.

## Ordered rule inventory

| Rule ID | Source | Target | Category | Rationale |
|---|---|---|---|---|
| `num_minus_one` | `minus one` | `-1` | numeric word | Explicit signed numeric expression in training data. |
| `join_kardo` | `kardo` | `kar do` | word joining | Separates a documented joined form. |
| `join_krdo` | `krdo` | `kar do` | word joining | Separates a documented abbreviated joined form. |
| `abbr_kro` | `kro` | `karo` | abbreviation | Expands a documented imperative abbreviation. |
| `vowel_lite` | `lite` | `light` | vowel omission | Repairs the controlled device spelling used in training. |
| `vowel_bnd` | `bnd` | `band` | vowel omission | Repairs the controlled action spelling used in training. |
| `num_hundred` | `hundred` | `100` | numeric word | Converts an unambiguous standalone numeric word. |
| `num_fifty` | `fifty` | `50` | numeric word | Converts an unambiguous standalone numeric word. |
| `num_twenty` | `twenty` | `20` | numeric word | Converts an unambiguous standalone numeric word. |
| `num_three` | `three` | `3` | numeric word | Converts an unambiguous standalone numeric word. |
| `num_two` | `two` | `2` | numeric word | Converts an unambiguous standalone numeric word. |
| `num_one` | `one` | `1` | numeric word | Converts an unambiguous standalone numeric word. |
| `num_zero` | `zero` | `0` | numeric word | Converts an unambiguous standalone numeric word. |

Matching is case-insensitive and restricted to token boundaries. The original capitalization and spacing remain unchanged unless a listed rule directly replaces that span.

## Explicit non-rules

- `full`, `max`, and `tez` are not converted to numeric values because their meaning depends on policy or context.
- `band` is not converted to `turn_off` or `close`; linguistic interpretation remains the interpreter's responsibility.
- `pankha` and `parda` are not translated because the shared interpreter already treats them as legitimate lexical device terms.
- English device names and technical words such as `light`, `fan`, `smart plug`, `curtain`, `brightness`, `speed`, and `temperature` are preserved.
- Multiword number sequences are preserved rather than compositionally guessed. A composition rule would require permitted development evidence and an approved rule specification. The explicitly documented signed phrase `minus one` is the only current multiword exception.
- The module does not guess missing devices, actions, locations, or parameters.

## Meaning-preservation policy

A normalization is permitted only when it represents a documented surface-form repair with a stable target. Ambiguous commands remain ambiguous after normalization. Validity is not determined here. Potential additions must be derived from permitted development evidence, documented with a new rule version, and tested for unintended substring or meaning changes before use.

