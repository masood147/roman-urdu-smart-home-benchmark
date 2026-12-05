# Pilot v0.3 candidate build report

- Version: `pilot-0.3.0-candidate`
- Active: no
- Rows: 219
- Groups: 68
- Preserved/migrated v0.2 rows: 120
- Newly planned rows: 99
- Split rows: {'test': 37, 'train': 138, 'validation': 44}
- Validity rows: {'ambiguous': 85, 'invalid_parameter': 18, 'malformed': 7, 'unavailable_device': 8, 'unsupported_action': 11, 'valid': 90}
- Validity groups: {'ambiguous': 26, 'invalid_parameter': 6, 'malformed': 2, 'unavailable_device': 2, 'unsupported_action': 4, 'valid': 28}
- Review status: pending independent human review for all rows

The build used the frozen migration plan, new-group manifest, candidate schema, candidate annotation policy, candidate location lexicon, and candidate home. It did not modify active v0.2 artifacts and did not run any research condition or held-out evaluation.
