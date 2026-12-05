"""Normalize explicit A-E answer choices produced by an AQuA CoT response."""

import re


PARENTHESIZED_CHOICE = re.compile(
    r"\b(?:final\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:)\s*"
    r"(?:(?:option|choice)\s*)?\(([A-E])\)",
    re.IGNORECASE,
)
LABELED_CHOICE = re.compile(
    r"\b(?:final\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:)\s*"
    r"(?:option|choice)\s+([A-E])(?=$|[.!?,;:\s])",
    re.IGNORECASE,
)
UPPERCASE_CHOICE = re.compile(
    r"\b(?:final\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:)\s*"
    r"([A-E])(?=$|[.!?,;:\s])"
)


def normalize_choice(text):
    text = str(text).strip()
    matches = [
        match
        for pattern in (PARENTHESIZED_CHOICE, LABELED_CHOICE, UPPERCASE_CHOICE)
        for match in pattern.finditer(text)
    ]
    if matches:
        last_match = max(matches, key=lambda match: match.start())
        return last_match.group(1).upper()

    standalone_match = re.fullmatch(r"\s*\(?([A-E])\)?[.!]?\s*", text, flags=re.IGNORECASE)
    if standalone_match:
        return standalone_match.group(1).upper()

    return ""
