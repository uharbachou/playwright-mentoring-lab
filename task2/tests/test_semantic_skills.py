import pytest

from tests.skill_matching import SemanticSkills


@pytest.mark.live
@pytest.mark.parametrize(
    ("actual", "expected", "equivalent"),
    [
        ("Postgres", "PostgreSQL", True),
        ("building RESTful web services", "REST API development", True),
        ("AI/ML", "artificial intelligence or machine learning", True),
        ("Experience in AI/ML", "artificial intelligence or machine learning", True),
        ("3+ years of Python experience", "Python programming", True),
        ("containerization with Docker", "Docker", True),
        ("MySQL", "PostgreSQL", False),
        ("GraphQL API development", "REST API development", False),
        ("Python snakes", "Python programming", False),
        ("No Python programming", "Python programming", False),
    ],
)
def test_semantic_matcher_calibration(skill_matcher, actual, expected, equivalent):
    assert skill_matcher.equivalent(actual, expected) == equivalent, (
        actual,
        expected,
        skill_matcher.similarity(actual, expected),
    )


def test_two_expected_skills_cannot_share_a_single_actual_match(monkeypatch):
    matcher = SemanticSkills(None)
    monkeypatch.setattr(matcher, "similarity", lambda actual, expected: 0.9)
    with pytest.raises(AssertionError, match="missing expected labels"):
        matcher.assert_labels(("one actual label",), ("first skill", "second skill"))


def test_best_match_does_not_block_a_second_valid_candidate(monkeypatch):
    matcher = SemanticSkills(None)
    scores = {
        ("x", "first"): 1.0,
        ("y", "first"): 0.8,
        ("x", "second"): 0.9,
        ("y", "second"): 0.1,
    }
    monkeypatch.setattr(
        matcher, "similarity", lambda actual, expected: scores[actual, expected]
    )
    matcher.assert_labels(("x", "y"), ("first", "second"))
