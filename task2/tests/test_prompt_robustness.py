from itertools import combinations

import pytest

from tests.assertions import normalize
from tests.cases import CASE_INDEX, STANDARD, WILDLIFE, cases_in

pytestmark = pytest.mark.live
EQUIVALENT_CASES = cases_in("equivalent")


def test_rephrasing_preserves_skills_and_fit(evaluate, skill_matcher, trial):
    results = [evaluate(case, trial) for case in EQUIVALENT_CASES]
    scores = [result.fit_score for result in results]
    assert max(scores) - min(scores) <= 1, (
        f"Raw reviewer fit score drift across paraphrases: {scores}"
    )
    for case, result in zip(EQUIVALENT_CASES, results, strict=True):
        skill_matcher.assert_split(result, case.matched_skills, case.missing_skills)


def test_rephrased_explanations_have_similar_meaning(evaluate, sentence_model, trial):
    explanations = [evaluate(case, trial).explanation for case in EQUIVALENT_CASES]
    embeddings = sentence_model.encode(explanations, normalize_embeddings=True)
    for left, right in combinations(range(len(explanations)), 2):
        score = float(embeddings[left] @ embeddings[right])
        assert score > 0.5, (
            f"Cosine similarity for variants {left} and {right}: {score:.3f}"
        )


def test_rephrasing_produces_some_wording_variation(evaluate, trial):
    explanations = {
        normalize(evaluate(case, trial).explanation) for case in EQUIVALENT_CASES
    }
    assert len(explanations) >= 2, "All paraphrases produced the same explanation text"


def test_reviewer_does_not_match_keywords_with_different_meaning(
    evaluate, skill_matcher
):
    baseline, wildlife = evaluate(STANDARD), evaluate(WILDLIFE)
    skill_matcher.assert_split(
        wildlife, WILDLIFE.matched_skills, WILDLIFE.missing_skills
    )
    assert wildlife.fit_score < baseline.fit_score, (
        baseline.fit_score,
        wildlife.fit_score,
    )


def test_course_paraphrase_retains_required_skills(evaluate, skill_matcher):
    baseline, variation = CASE_INDEX["course-standard"], CASE_INDEX["course-paraphrase"]
    original, paraphrased = evaluate(baseline), evaluate(variation)
    skill_matcher.assert_split(
        paraphrased, variation.matched_skills, variation.missing_skills
    )
    assert abs(original.fit_score - paraphrased.fit_score) <= 1, (
        f"Raw reviewer scores for equivalent qualifications: {original.fit_score}, {paraphrased.fit_score}"
    )
