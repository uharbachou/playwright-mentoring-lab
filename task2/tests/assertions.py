"""Assertion helpers shared by independent quality checks."""

import re
from collections.abc import Sequence

from cv_reviewer import CandidateEvaluation, EvaluationList
from tests.skill_matching import SemanticSkills, label_words


def normalize(text: str) -> str:
    return " ".join(label_words(text))


def assert_evaluation_count(result: EvaluationList, count: int = 1) -> None:
    assert isinstance(result, EvaluationList), f"Invalid result type: {type(result)}"
    assert len(result.evaluations) == count, f"Expected {count} evaluations: {result}"


def assert_skill_lists_are_disjoint(evaluation: CandidateEvaluation) -> None:
    matched, missing = evaluation.matched_skills, evaluation.missing_skills
    for labels in (matched, missing):
        assert all(label.strip() for label in labels), f"Blank skill in {labels!r}"
        assert len({normalize(label) for label in labels}) == len(labels), (
            f"Duplicate skill in {labels!r}"
        )
    overlap = {normalize(label) for label in matched} & {
        normalize(label) for label in missing
    }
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
    classifier,
    output: str,
    evidence: str,
    known_skills: Sequence[str],
    matcher: SemanticSkills,
) -> set[str]:
    normalized_evidence = normalize(evidence)
    evidence_entities = ner_entities(classifier, evidence)
    return {
        entity
        for entity in ner_entities(classifier, output)
        if entity not in evidence_entities
        and not in_source(entity, normalized_evidence)
        and not any(matcher.equivalent(entity, skill) for skill in known_skills)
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
