import pytest

pytestmark = pytest.mark.phoenix


@pytest.mark.parametrize("case", ["to_json", "to_gherkin", "clarify", "complex"])
@pytest.mark.parametrize("metric", ["tool_calling", "conversion_quality"])
def test_phoenix_evaluation(case, metric, run_case, telemetry):
    grades = getattr(telemetry, metric)(run_case(case))
    assert not grades.empty
    assert grades["result.explanation"].fillna("").str.strip().ne("").all()
    failures = grades[(grades["result.label"] != "correct") | (grades["result.score"] != 1)]
    assert failures.empty, failures["result.explanation"].to_dict()
