"""Deterministic, conservative normalization for Roman Urdu smart-home text.

Rules are derived from the training split of pilot-0.2.0. The normalizer does
not inspect dataset rows at runtime and does not infer devices, actions, gold
labels, or validity. Every applied transformation is returned for auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class NormalizationRule:
    rule_id: str
    pattern: re.Pattern[str]
    replacement: str
    category: str


def _word_rule(rule_id: str, source: str, target: str, category: str) -> NormalizationRule:
    return NormalizationRule(
        rule_id=rule_id,
        pattern=re.compile(rf"(?<![A-Za-z0-9_]){re.escape(source)}(?![A-Za-z0-9_])", re.IGNORECASE),
        replacement=target,
        category=category,
    )


# Ordered rules make behavior reproducible. Longer/multi-token rules precede
# their component tokens. All examples used to justify these rules occur in
# the training split; the held-out test split is not loaded or consulted.
RULES: tuple[NormalizationRule, ...] = (
    _word_rule("num_minus_one", "minus one", "-1", "numeric_word"),
    _word_rule("join_kardo", "kardo", "kar do", "word_join"),
    _word_rule("join_krdo", "krdo", "kar do", "word_join"),
    _word_rule("abbr_kro", "kro", "karo", "abbreviation"),
    _word_rule("vowel_lite", "lite", "light", "vowel_omission"),
    _word_rule("vowel_bnd", "bnd", "band", "vowel_omission"),
    _word_rule("num_hundred", "hundred", "100", "numeric_word"),
    _word_rule("num_fifty", "fifty", "50", "numeric_word"),
    _word_rule("num_twenty", "twenty", "20", "numeric_word"),
    _word_rule("num_three", "three", "3", "numeric_word"),
    _word_rule("num_two", "two", "2", "numeric_word"),
    _word_rule("num_one", "one", "1", "numeric_word"),
    _word_rule("num_zero", "zero", "0", "numeric_word"),
)

NUMERIC_WORD_SEQUENCE = re.compile(
    r"(?<![A-Za-z0-9_])(?:zero|one|two|three|twenty|fifty|hundred)"
    r"(?:\s+(?:zero|one|two|three|twenty|fifty|hundred))+(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


class RomanUrduNormalizer:
    """Apply the fixed training-derived rule inventory in a stable order."""

    rules = RULES

    def normalize(self, command_text: str) -> dict[str, Any]:
        original = command_text if isinstance(command_text, str) else ""
        normalized = original
        transformations: list[dict[str, Any]] = []

        protected_sequences: list[str] = []

        def protect_sequence(match: re.Match[str]) -> str:
            protected_sequences.append(match.group(0))
            return f"__numeric_sequence_{len(protected_sequences) - 1}__"

        for index, rule in enumerate(self.rules):
            def replace(match: re.Match[str]) -> str:
                transformations.append(
                    {
                        "rule_id": rule.rule_id,
                        "category": rule.category,
                        "source": match.group(0),
                        "target": rule.replacement,
                    }
                )
                return rule.replacement

            normalized = rule.pattern.sub(replace, normalized)
            if index == 0:
                # Do not guess how an undocumented multiword number composes.
                # The one approved signed phrase above is handled first.
                normalized = NUMERIC_WORD_SEQUENCE.sub(protect_sequence, normalized)

        for index, sequence in enumerate(protected_sequences):
            normalized = normalized.replace(f"__numeric_sequence_{index}__", sequence)

        return {
            "original_text": original,
            "normalized_text": normalized,
            "normalization_applied": bool(transformations),
            "transformations": transformations,
            "rule_version": "pilot-0.2-train-v1",
        }

