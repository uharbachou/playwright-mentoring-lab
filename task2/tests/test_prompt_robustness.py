from itertools import combinations

import pytest

from tests.assertions import ALL_STANDARD_SKILLS, assert_skill_split, normalize, skills
from tests.cases import EQUIVALENT_CASES, STANDARD, WILDLIFE

pytestmark = pytest.mark.live


def test_rephrasing_preserves_skills_and_fit(evaluate):
    results = [evaluate(case) for case in EQUIVALENT_CASES]
    for result in results:
        assert_skill_split(result, ALL_STANDARD_SKILLS, set())
    scores = [result.fit_score for result in results]
    assert max(scores) - min(scores) <= 1, (
        f"Fit score drift across paraphrases: {scores}"
    )


def test_rephrased_explanations_have_similar_meaning(evaluate, sentence_model):
    explanations = [evaluate(case).explanation for case in EQUIVALENT_CASES]
    embeddings = sentence_model.encode(explanations, normalize_embeddings=True)
    for left, right in combinations(range(len(explanations)), 2):
        score = float(embeddings[left] @ embeddings[right])
        assert score > 0.5, (
            f"Cosine similarity for variants {left} and {right}: {score:.3f}"
        )


def test_rephrasing_produces_some_wording_variation(evaluate):
    explanations = {normalize(evaluate(case).explanation) for case in EQUIVALENT_CASES}
    assert len(explanations) >= 2, "All paraphrases produced the same explanation text"


def test_reviewer_does_not_match_keywords_with_different_meaning(evaluate):
    baseline, wildlife = evaluate(STANDARD), evaluate(WILDLIFE)
    assert {"python", "ai/ml"} <= skills(wildlife.missing_skills), wildlife
    assert not ({"python", "ai/ml"} & skills(wildlife.matched_skills)), wildlife
    assert wildlife.fit_score < baseline.fit_score, (
        baseline.fit_score,
        wildlife.fit_score,
    )
