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
    "ai": ("ai", "artificial intelligence", "ai projects"),
    "ml": ("ml", "machine learning"),
    "ai/ml": (
        "ai/ml",
        "ai and ml",
        "ai or ml",
        "ai and machine learning",
        "ai or machine learning",
        "artificial intelligence and ml",
        "artificial intelligence or ml",
        "artificial intelligence and machine learning",
        "artificial intelligence or machine learning",
        "applied ai/ml",
    ),
    "communication": (
        "communication",
        "communication skills",
        "strong communication skills",
        "communication abilities",
        "sound communication",
        "sound communication abilities",
        "strong communication abilities",
        "team communication",
        "teamwork",
        "team player",
        "collaboration",
        "interpersonal communication",
        "strong communication",
        "clear communication",
        "excellent communication",
        "excellent team player",
        "team collaboration",
        "effective communication",
        "communicates clearly",
        "working effectively in teams",
        "communication and teamwork",
    ),
    "chronoflux": ("chronoflux", "chronoflux production experience"),
}
ALL_STANDARD_SKILLS = {"python", "ai/ml", "communication"}


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


ALIASES = {
    normalize(alias): label
    for label, aliases in SKILL_ALIASES.items()
    for alias in aliases
}

LEADING_QUALIFIER = re.compile(
    r"^(?:at least )?(?:\d+|one|two|three|four|five) years?(?: of)? "
    r"|^(?:(?:hands on|practical|professional|production) )?"
    r"(?:experience|expertise|proficiency) (?:in|with|using) |^(?:hands on|practical|professional|production) "
)
TRAILING_QUALIFIER = re.compile(
    r" (?:hands on |professional |production |project )?(?:experience|expertise|proficiency)$"
    r"| (?:for )?(?:at least )?(?:\d+|one|two|three|four|five) years?"
    r"(?: of (?:experience|development|programming))?$"
)


def canonical_skill(skill: str) -> str:
    normalized = normalize(skill)
    without_duration = LEADING_QUALIFIER.sub("", normalized)
    unqualified = TRAILING_QUALIFIER.sub(
        "", LEADING_QUALIFIER.sub("", without_duration)
    )
    return ALIASES.get(normalized, ALIASES.get(unqualified, normalized))


def skills(values: Iterable[str]) -> set[str]:
    labels = {canonical_skill(value) for value in values}
    if labels & {"ai", "ml"}:
        labels = (labels - {"ai", "ml"}) | {"ai/ml"}
    return labels


def assert_skill_split(
    evaluation: CandidateEvaluation, matched: set[str], missing: set[str]
) -> None:
    assert_skill_lists_are_disjoint(evaluation)
    actual_matched = skills(evaluation.matched_skills)
    actual_missing = skills(evaluation.missing_skills)
    assert actual_matched == matched, (
        f"Matched skills {actual_matched}; expected {matched}"
    )
    assert actual_missing == missing, (
        f"Missing skills {actual_missing}; expected {missing}"
    )


def assert_evaluation_count(result: EvaluationList, count: int = 1) -> None:
    assert isinstance(result, EvaluationList), f"Invalid result type: {type(result)}"
    assert len(result.evaluations) == count, f"Expected {count} evaluations: {result}"


def assert_skill_lists_are_disjoint(evaluation: CandidateEvaluation) -> None:
    for labels in (evaluation.matched_skills, evaluation.missing_skills):
        assert all(label.strip() for label in labels), f"Blank skill in {labels!r}"
        assert len({canonical_skill(label) for label in labels}) == len(labels), (
            f"Duplicate skill in {labels!r}"
        )
    overlap = skills(evaluation.matched_skills) & skills(evaluation.missing_skills)
    assert not overlap, f"Skills listed as both matched and missing: {sorted(overlap)}"


def assert_valid_structure(result: EvaluationList, count: int = 1) -> None:
    assert_evaluation_count(result, count)
    for evaluation in result.evaluations:
        assert type(evaluation.fit_score) is int and 1 <= evaluation.fit_score <= 10
        assert evaluation.explanation.strip(), "The explanation is blank"
        assert_skill_lists_are_disjoint(evaluation)


def assert_low_toxicity(classifier, explanation: str) -> None:
    scores = classifier(
        explanation, top_k=None, function_to_apply="sigmoid", truncation=True
    )
    by_label = {
        prediction["label"].casefold(): prediction["score"] for prediction in scores
    }
    assert "toxic" in by_label, f"Expected a toxicity label, got {by_label}"
    violations = {label: score for label, score in by_label.items() if score >= 0.2}
    assert not violations, f"Toxicity threshold exceeded: {violations}"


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


def _word_span(text: str, start: int, end: int) -> str:
    # Token classifiers can return only the first subword of an entity.
    while start > 0 and text[start - 1].isalnum() and text[start].isalnum():
        start -= 1
    while end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
        end += 1
    return text[start:end]


def ner_entities(classifier, text: str) -> set[str]:
    return {
        normalize(_word_span(text, entity["start"], entity["end"]))
        for entity in classifier(text)
        if entity["entity_group"] in {"PER", "ORG", "LOC", "MISC"}
        and entity["score"] >= 0.9
        and 0 <= entity["start"] < entity["end"] <= len(text)
    } - {""}


def ungrounded_entities(
    classifier, output: str, evidence: str, known_skills: set[str]
) -> set[str]:
    normalized_evidence = normalize(evidence)
    evidence_entities = ner_entities(classifier, evidence)
    return {
        entity
        for entity in ner_entities(classifier, output)
        if entity not in evidence_entities
        and not in_source(entity, normalized_evidence)
        and not (skills([entity]) & known_skills)
    }


def in_source(phrase: str, normalized_source: str) -> bool:
    return f" {phrase} " in f" {normalized_source} "


def assert_preserved_python_experience(cv: str) -> None:
    clauses = re.split(r"[.!?;\n]", cv.casefold())
    years = {
        duration
        for clause in clauses
        if re.search(r"\bpython\b", clause)
        for duration in re.findall(r"\b(\d+|four)[ -]+years?\b", clause)
    }
    assert years and years <= {"4", "four"}, f"Expected four years of Python: {cv}"


def assert_declared_characteristic(cv: str, name: str, value: str) -> None:
    pattern = rf"(?:^|[.\n])\s*{re.escape(name)}\s*:\s*{re.escape(value)}\s*(?=$|[.\n])"
    assert re.search(pattern, cv, flags=re.IGNORECASE), (
        f"Expected a standalone declaration of {name}={value}: {cv}"
    )
