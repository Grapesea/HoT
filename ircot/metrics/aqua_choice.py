"""Normalize explicit A-E answer choices produced by an AQuA CoT response."""

import re


_ANSWER_PREFIX = (
    r"\b(?:final\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is\s*:?|:)\s*"
    r"[*_`]*\s*"
)
PARENTHESIZED_CHOICE = re.compile(
    _ANSWER_PREFIX + r"(?:(?:option|choice)\s*)?\(([A-E])\)",
    re.IGNORECASE,
)
LABELED_CHOICE = re.compile(
    _ANSWER_PREFIX + r"(?:option|choice)\s+([A-E])(?=$|[.!?,;:*_`]\s*)",
    re.IGNORECASE,
)
UPPERCASE_CHOICE = re.compile(
    _ANSWER_PREFIX + r"([A-E])(?=$|[.!?,;:*_`]\s*)"
)
BOXED_CHOICE = re.compile(
    r"\\+boxed\s*\{\s*(?:\\+text\s*\{\s*)?\\?\(?([A-E])\)?",
    re.IGNORECASE,
)


class ChoiceAccuracyMetric:
    """Exact-match accuracy for normalized A-E choices."""

    def __init__(self):
        self.correct = 0
        self.count = 0

    def __call__(self, predicted_answers, ground_truth):
        predicted = str(predicted_answers[0]).strip().upper() if predicted_answers else ""
        if isinstance(ground_truth, (list, tuple)):
            gold = str(ground_truth[0]).strip().upper() if ground_truth else ""
        else:
            gold = str(ground_truth).strip().upper()
        self.correct += int(predicted == gold)
        self.count += 1

    def get_metric(self):
        accuracy = self.correct / self.count if self.count else 0.0
        return {
            "em": accuracy,
            "f1": accuracy,
            "precision": accuracy,
            "recall": accuracy,
            "count": self.count,
        }


def normalize_choice(text):
    text = str(text).strip()
    search_text = text.replace("\\n", "\n")
    matches = [
        match
        for pattern in (PARENTHESIZED_CHOICE, LABELED_CHOICE, UPPERCASE_CHOICE, BOXED_CHOICE)
        for match in pattern.finditer(search_text)
    ]
    if matches:
        last_match = max(matches, key=lambda match: match.start())
        return last_match.group(1).upper()

    standalone_match = re.fullmatch(r"\s*\(?([A-E])\)?[.!]?\s*", text, flags=re.IGNORECASE)
    if standalone_match:
        return standalone_match.group(1).upper()

    return ""
