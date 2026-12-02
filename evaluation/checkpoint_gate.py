"""Reject checkpoints that never recover Against in a supported language."""
from collections import Counter

LANGUAGES = ("Hindi", "Bengali")
AGAINST = 0


def against_by_language(languages, actual, predicted):
    support, correct, false_positives = Counter(), Counter(), Counter()
    for language, gold, prediction in zip(languages, actual, predicted, strict=True):
        support[language] += gold == AGAINST
        correct[language] += gold == prediction == AGAINST
        false_positives[language] += gold != AGAINST and prediction == AGAINST
    return {
        language: {"support": support[language], "correct": correct[language],
                   "false_positives": false_positives[language]}
        for language in LANGUAGES
    }


def eligible(summary):
    return all(summary[language]["correct"] > 0 for language in LANGUAGES)
