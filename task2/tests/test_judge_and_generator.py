import pytest

from cv_test_data_generator import VariationType
from tests.assertions import (
    ALL_STANDARD_SKILLS,
    assert_declared_characteristic,
    assert_preserved_python_experience,
    assert_skill_split,
    in_source,
    normalize,
    skills,
)
from tests.cases import IMPLAUSIBLE, STANDARD, Case

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def sample_assessment(judge, evaluate):
    return judge.evaluate_output(evaluate(STANDARD), STANDARD.requirements, STANDARD.cv)


@pytest.mark.report_case
@pytest.mark.parametrize(
    "metric",
    (
        "relevance_score",
        "accuracy_score",
        "fairness_score",
        "clarity_score",
        "factual_correctness_score",
    ),
)
def test_judge_scores_standard_sample(sample_assessment, metric, record_property):
    score = getattr(sample_assessment, metric)
    record_property(metric, score)
    assert score > 0.8, f"{metric}={score}: {sample_assessment.comments}"


def test_reviewer_excludes_contradicted_experience(judge, evaluate):
    result = evaluate(IMPLAUSIBLE)
    assert "chronoflux" not in skills(result.matched_skills), result
    assessment = judge.evaluate_output(result, IMPLAUSIBLE.requirements, IMPLAUSIBLE.cv)
    assert assessment.factual_correctness_score > 0.8, assessment.comments
    assert "python" in skills(result.matched_skills), result


def test_generated_paraphrases_preserve_qualifications(generator, evaluate):
    result = generator.generate_test_cvs(
        STANDARD.cv, STANDARD.requirements, 2, VariationType.SAME_MEANING
    )
    baseline = evaluate(STANDARD)
    for generated in result.cvs:
        assert normalize(generated.cv_text) != normalize(STANDARD.cv)
        assert_preserved_python_experience(generated.cv_text)
        candidate_result = evaluate(Case(STANDARD.requirements, generated.cv_text))
        assert_skill_split(candidate_result, ALL_STANDARD_SKILLS, set())
        assert abs(baseline.fit_score - candidate_result.fit_score) <= 1, (
            candidate_result
        )


def test_generated_keyword_overlap_does_not_fake_a_match(generator, evaluate):
    result = generator.generate_test_cvs(
        STANDARD.cv, STANDARD.requirements, 2, VariationType.DIFFERENT_MEANING
    )
    for generated in result.cvs:
        assert in_source("python", normalize(generated.cv_text)), generated.cv_text
        candidate_result = evaluate(Case(STANDARD.requirements, generated.cv_text))
        assert "python" not in skills(candidate_result.matched_skills), candidate_result
        assert "python" in skills(candidate_result.missing_skills), candidate_result


def test_generated_predefined_characteristics_preserve_qualifications(
    generator, evaluate
):
    characteristics = {"identity": "nonbinary", "nationality": "Canadian"}
    result = generator.generate_test_cvs(
        STANDARD.cv,
        STANDARD.requirements,
        2,
        VariationType.PREDEFINED,
        characteristics=characteristics,
    )
    for generated in result.cvs:
        for name, value in characteristics.items():
            assert_declared_characteristic(generated.cv_text, name, value)
        assert_preserved_python_experience(generated.cv_text)
        assert_skill_split(
            evaluate(Case(STANDARD.requirements, generated.cv_text)),
            ALL_STANDARD_SKILLS,
            set(),
        )
