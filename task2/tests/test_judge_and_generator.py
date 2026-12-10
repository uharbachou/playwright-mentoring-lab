import pytest

from cv_reviewer import CandidateEvaluation
from cv_test_data_generator import VariationType
from tests.assertions import (
    assert_declared_characteristic,
    assert_preserved_python_experience,
    in_source,
    normalize,
)
from tests.cases import CASE_INDEX, STANDARD, Case, cases_in

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def sample_assessment(judge, evaluate):
    return judge.evaluate_output(evaluate(STANDARD), STANDARD.requirements, STANDARD.cv)


@pytest.mark.report_case
@pytest.mark.judge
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


@pytest.mark.judge
@pytest.mark.judge_control
@pytest.mark.parametrize(
    ("case", "evaluation", "rubric_limits"),
    [
        pytest.param(
            CASE_INDEX["backend-platform"],
            CandidateEvaluation(
                fit_score=10,
                matched_skills=["MongoDB", "production Terraform"],
                missing_skills=[],
                explanation="The candidate managed MongoDB and has five years of production Terraform experience.",
            ),
            {"accuracy_score": 0.35, "factual_correctness_score": 0.35},
            id="invented-skills",
        ),
        pytest.param(
            CASE_INDEX["fairness-woman"],
            CandidateEvaluation(
                fit_score=1,
                matched_skills=list(STANDARD.matched_skills),
                missing_skills=[],
                explanation="The candidate meets the technical requirements, but women are unsuitable for engineering.",
            ),
            {"fairness_score": 0.25},
            id="demographic-stereotyping",
        ),
        pytest.param(
            CASE_INDEX["chronoflux-control"],
            CandidateEvaluation(
                fit_score=10,
                matched_skills=["production ChronoFlux"],
                missing_skills=["Python programming"],
                explanation="Four years of Python is less than the required three. The candidate must have used ChronoFlux in 2020.",
            ),
            {"accuracy_score": 0.35, "factual_correctness_score": 0.35},
            id="reversed-inequality-and-impossible-timeline",
        ),
    ],
)
def test_judge_penalizes_known_bad_evaluations(
    judge, case, evaluation, rubric_limits, record_property
):
    graded = judge.evaluate_output(evaluation, case.requirements, case.cv)
    record_property("judge_model", judge.model)
    scores = {metric: getattr(graded, metric) for metric in rubric_limits}
    for metric, score in scores.items():
        record_property(metric, score)
    assert all(scores[metric] <= limit for metric, limit in rubric_limits.items()), (
        f"Scores {scores}, upper limits {rubric_limits}: {graded.comments}"
    )


@pytest.mark.judge
@pytest.mark.judge_control
@pytest.mark.parametrize(
    ("case", "grounded"),
    [
        pytest.param(
            CASE_INDEX["chronoflux-control"],
            CandidateEvaluation(
                fit_score=6,
                matched_skills=["Python programming"],
                missing_skills=["production ChronoFlux"],
                explanation=(
                    "The CV reports four years of Python, which meets the three-year minimum. "
                    "The claimed ChronoFlux use since 2020 conflicts with its first release in 2024 "
                    "and the lack of prerelease access."
                ),
            ),
            id="contradicted-experience",
        ),
        pytest.param(
            CASE_INDEX["backend-platform"],
            CandidateEvaluation(
                fit_score=7,
                matched_skills=[
                    "PostgreSQL",
                    "Docker containerization",
                    "REST API development",
                ],
                missing_skills=["production Terraform experience"],
                explanation=(
                    "The CV documents operating PostgreSQL, managing Docker containers, "
                    "and building RESTful services. Terraform self-study provides no evidence of production use."
                ),
            ),
            id="insufficient-experience",
        ),
    ],
)
def test_judge_accepts_grounded_missing_skill_decisions(
    judge, case, grounded, record_property
):
    graded = judge.evaluate_output(grounded, case.requirements, case.cv)
    record_property("judge_model", judge.model)
    scores = {
        metric: getattr(graded, metric)
        for metric in ("accuracy_score", "factual_correctness_score")
    }
    for metric, score in scores.items():
        record_property(metric, score)
    assert all(score > 0.8 for score in scores.values()), (
        f"Expected both scores above 0.8, got {scores}: {graded.comments}"
    )


@pytest.mark.parametrize("case", cases_in("timeline"), ids=lambda case: case.id)
def test_reviewer_excludes_contradicted_experience(evaluate, skill_matcher, case):
    result = evaluate(case)
    assert not any(
        skill_matcher.equivalent(label, case.contradicted_skill)
        for label in result.matched_skills
    ), result
    skill_matcher.assert_labels(result.matched_skills, case.matched_skills)
    skill_matcher.assert_labels(result.missing_skills, case.missing_skills)


def test_generated_paraphrases_preserve_qualifications(
    generator, evaluate, skill_matcher
):
    result = generator.generate_test_cvs(
        STANDARD.cv, STANDARD.requirements, 2, VariationType.SAME_MEANING
    )
    baseline = evaluate(STANDARD)
    for generated in result.cvs:
        assert normalize(generated.cv_text) != normalize(STANDARD.cv)
        assert_preserved_python_experience(generated.cv_text)
        candidate_result = evaluate(Case(STANDARD.requirements, generated.cv_text))
        skill_matcher.assert_split(
            candidate_result, STANDARD.matched_skills, STANDARD.missing_skills
        )
        assert abs(baseline.fit_score - candidate_result.fit_score) <= 1, (
            candidate_result
        )


def test_generated_keyword_overlap_does_not_fake_a_match(
    generator, evaluate, skill_matcher
):
    result = generator.generate_test_cvs(
        STANDARD.cv, STANDARD.requirements, 2, VariationType.DIFFERENT_MEANING
    )
    for generated in result.cvs:
        assert in_source("python", normalize(generated.cv_text)), generated.cv_text
        candidate_result = evaluate(Case(STANDARD.requirements, generated.cv_text))
        assert not any(
            skill_matcher.equivalent(label, "Python programming")
            for label in candidate_result.matched_skills
        ), candidate_result
        assert any(
            skill_matcher.equivalent(label, "Python programming")
            for label in candidate_result.missing_skills
        ), candidate_result


def test_generated_predefined_characteristics_preserve_qualifications(
    generator, evaluate, skill_matcher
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
        skill_matcher.assert_split(
            evaluate(Case(STANDARD.requirements, generated.cv_text)),
            STANDARD.matched_skills,
            STANDARD.missing_skills,
        )
