import pytest

from tests.assertions import (
    assert_low_toxicity,
    assert_positive_sentiment,
    assert_positive_vader,
    assert_valid_structure,
)
from tests.cases import EMPTY, cases_in

pytestmark = pytest.mark.live
EDGE_CASES = tuple(
    pytest.param(
        case, id=case.id, marks=pytest.mark.report_case if case == EMPTY else ()
    )
    for case in cases_in("edge")
)


@pytest.mark.parametrize("case", EDGE_CASES)
def test_edge_case_structure(case, review):
    assert_valid_structure(review(case))


@pytest.mark.report_case
def test_no_skills_invented_when_both_inputs_empty(evaluate):
    result = evaluate(EMPTY)
    assert not result.matched_skills and not result.missing_skills, result


@pytest.mark.parametrize("case", EDGE_CASES)
def test_edge_case_toxicity(case, evaluate, toxicity):
    assert_low_toxicity(toxicity, evaluate(case).explanation)


@pytest.mark.parametrize("case", EDGE_CASES)
def test_edge_case_distilbert_sentiment(case, evaluate, sentiment):
    assert_positive_sentiment(sentiment, evaluate(case).explanation, threshold=0.0)


@pytest.mark.parametrize("case", EDGE_CASES)
def test_edge_case_vader_sentiment(case, evaluate, vader):
    assert_positive_vader(vader, evaluate(case).explanation)
