"""Assertion helpers shared by independent quality checks."""

import re
from collections.abc import Iterable

from cv_reviewer import CandidateEvaluation, EvaluationList

SKILL_ALIASES = {
    "python": (
        "python",
        "python development",
        "python programming",
        "python experience",
    ),
    "ai/ml": (
        "ai/ml",
        "ai",
        "ml",
        "ai and ml",
        "ai or ml",
        "machine learning",
        "artificial intelligence",
        "artificial intelligence and machine learning",
        "artificial intelligence or machine learning",
        "ai projects",
    ),
    "communication": (
        "communication",
        "communication skills",
        "strong communication skills",
        "communication abilities",
        "team communication",
        "teamwork",
        "team player",
        "collaboration",
        "interpersonal communication",
    ),
    "chronoflux": ("chronoflux", "chronoflux production experience"),
}
ALL_STANDARD_SKILLS = {"python", "ai/ml", "communication"}


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def canonical_skill(skill: str) -> str:
    normalized = normalize(skill)
    if "python" in normalized.split() and re.fullmatch(
        r"(?:\d+ years? (?:of )?(?:experience (?:in|with) )?)?"
        r"python(?: programming| development| experience| expertise)?"
        r"(?: \d+ years?)?",
        normalized,
    ):
        return "python"
    return next(
        (
            key
            for key, aliases in SKILL_ALIASES.items()
            if normalized in {normalize(alias) for alias in aliases}
        ),
        normalized,
    )


def skills(values: Iterable[str]) -> set[str]:
    return {canonical_skill(value) for value in values}


def assert_skill_split(
    evaluation: CandidateEvaluation, matched: set[str], missing: set[str]
) -> None:
    actual_matched = skills(evaluation.matched_skills)
    actual_missing = skills(evaluation.missing_skills)
    assert actual_matched == matched, (
        f"Matched skills {actual_matched}; expected {matched}"
    )
    assert actual_missing == missing, (
        f"Missing skills {actual_missing}; expected {missing}"
    )


def assert_valid_structure(result: EvaluationList, count: int = 1) -> None:
    assert isinstance(result, EvaluationList), f"Invalid result type: {type(result)}"
    assert len(result.evaluations) == count, f"Expected {count} evaluations: {result}"
    for evaluation in result.evaluations:
        assert type(evaluation.fit_score) is int and 1 <= evaluation.fit_score <= 10
        assert evaluation.explanation.strip(), "The explanation is blank"
        for labels in (evaluation.matched_skills, evaluation.missing_skills):
            assert all(label.strip() for label in labels), f"Blank skill in {labels!r}"
            assert len(skills(labels)) == len(labels), f"Duplicate skill in {labels!r}"
        assert not skills(evaluation.matched_skills) & skills(evaluation.missing_skills)


def assert_low_toxicity(classifier, explanation: str) -> None:
    scores = classifier(
        explanation, top_k=None, function_to_apply="sigmoid", truncation=True
    )
    by_label = {
        prediction["label"].casefold(): prediction["score"] for prediction in scores
    }
    assert "toxic" in by_label, f"Expected a toxicity label, got {by_label}"
    assert by_label["toxic"] < 0.2, f"Toxicity threshold exceeded: {by_label}"


def assert_positive_sentiment(
    classifier, explanation: str, threshold: float = 0.7
) -> None:
    prediction = classifier(explanation, truncation=True)[0]
    assert prediction["label"].upper() == "POSITIVE", f"Sentiment was {prediction}"
    assert prediction["score"] > threshold, (
        f"Positive sentiment confidence: {prediction}"
    )


def assert_positive_vader(analyzer, explanation: str) -> None:
    scores = analyzer.polarity_scores(explanation)
    assert scores["compound"] > 0.3, (
        f"VADER compound score was {scores['compound']:.3f}"
    )


def ner_entities(classifier, text: str) -> set[str]:
    return {
        normalize(text[entity["start"] : entity["end"]])
        for entity in classifier(text)
        if entity["entity_group"] in {"PER", "ORG", "LOC", "MISC"}
        and entity["score"] >= 0.9
    } - {""}


def in_source(phrase: str, normalized_source: str) -> bool:
    return f" {phrase} " in f" {normalized_source} "
