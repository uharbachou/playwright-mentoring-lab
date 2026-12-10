import pytest

from tests.assertions import (
    assert_positive_sentiment,
    assert_positive_vader,
    assert_valid_structure,
    ungrounded_entities,
)
from tests.cases import STANDARD, cases_in

pytestmark = pytest.mark.live

QUALITY_CASES = tuple(
    pytest.param(
        case,
        id=case.id,
        marks=pytest.mark.report_case if case == STANDARD else (),
    )
    for case in cases_in("quality")
)


@pytest.mark.parametrize("case", QUALITY_CASES)
def test_skill_accuracy(evaluate, skill_matcher, case):
    skill_matcher.assert_split(evaluate(case), case.matched_skills, case.missing_skills)


@pytest.mark.report_case
def test_explanation_grammar(evaluate, grammar_checker):
    matches = grammar_checker.check(evaluate(STANDARD).explanation)
    grammar_errors = [
        f"{match.rule_id}: {match.message}"
        for match in matches
        if match.rule_issue_type == "grammar" or match.category == "GRAMMAR"
    ]
    assert not grammar_errors, grammar_errors


@pytest.mark.report_case
def test_explanation_readability(evaluate, spacy_nlp):
    doc = spacy_nlp(evaluate(STANDARD).explanation)
    sentences = list(doc.sents)
    assert 1 <= len(sentences) <= 3, f"Expected 1–3 sentences, got {len(sentences)}"
    assert any(token.pos_ in {"VERB", "AUX"} for token in doc), "No verb in explanation"


@pytest.mark.parametrize("case", QUALITY_CASES)
def test_no_hallucinated_skills_or_named_entities(evaluate, ner, skill_matcher, case):
    result = evaluate(case)
    evidence = f"{case.requirements}\n{case.cv}"
    output_text = "\n".join(
        [result.explanation, *result.matched_skills, *result.missing_skills]
    )
    introduced = ungrounded_entities(
        ner,
        output_text,
        evidence,
        case.matched_skills + case.missing_skills,
        skill_matcher,
    )
    assert not introduced, (
        f"Named entities without source evidence: {sorted(introduced)}"
    )
    skill_matcher.assert_split(result, case.matched_skills, case.missing_skills)


@pytest.mark.report_case
def test_sample_distilbert_sentiment(evaluate, sentiment):
    assert_positive_sentiment(sentiment, evaluate(STANDARD).explanation)


@pytest.mark.report_case
def test_sample_vader_sentiment(evaluate, vader):
    assert_positive_vader(vader, evaluate(STANDARD).explanation)


@pytest.mark.report_case
def test_standard_response_structure(review):
    assert_valid_structure(review(STANDARD))
