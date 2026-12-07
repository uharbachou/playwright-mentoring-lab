import pytest

from tests.assertions import (
    ALL_STANDARD_SKILLS,
    assert_positive_sentiment,
    assert_positive_vader,
    assert_skill_split,
    in_source,
    ner_entities,
    normalize,
)
from tests.cases import PARTIAL, STANDARD

pytestmark = pytest.mark.live

QUALITY_CASES = (
    pytest.param(
        STANDARD, ALL_STANDARD_SKILLS, set(), id="sample", marks=pytest.mark.report_case
    ),
    pytest.param(PARTIAL, {"python", "ai/ml"}, {"communication"}, id="partial"),
)


@pytest.mark.parametrize(("case", "matched", "missing"), QUALITY_CASES)
def test_skill_accuracy(evaluate, case, matched, missing):
    assert_skill_split(evaluate(case), matched, missing)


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


@pytest.mark.parametrize(("case", "matched", "missing"), QUALITY_CASES)
def test_no_hallucinated_skills_or_named_entities(
    evaluate, ner, case, matched, missing
):
    result = evaluate(case)
    evidence = f"{case.requirements}\n{case.cv}"
    normalized_evidence = normalize(evidence)
    evidence_entities = ner_entities(ner, evidence)
    output_text = "\n".join(
        [result.explanation, *result.matched_skills, *result.missing_skills]
    )
    introduced = {
        entity
        for entity in ner_entities(ner, output_text)
        if entity not in evidence_entities
        and not in_source(entity, normalized_evidence)
    }

    # The NER model recognizes named entities. The curated labels cover skills.
    assert not introduced, (
        f"Named entities without source evidence: {sorted(introduced)}"
    )
    assert_skill_split(result, matched, missing)


@pytest.mark.report_case
def test_sample_distilbert_sentiment(evaluate, sentiment):
    assert_positive_sentiment(sentiment, evaluate(STANDARD).explanation)


@pytest.mark.report_case
def test_sample_vader_sentiment(evaluate, vader):
    assert_positive_vader(vader, evaluate(STANDARD).explanation)
