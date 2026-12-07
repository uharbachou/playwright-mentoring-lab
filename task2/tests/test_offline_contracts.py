"""Exercise the real Python code with deterministic provider responses."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

import cv_reviewer
import llm_support
from cv_judge import CVJudge, JudgeResult
from cv_reviewer import (
    CandidateCVReviewer,
    CandidateEvaluation,
    EvaluationList,
    ReviewerAssessment,
    ReviewerBatch,
)
from cv_test_data_generator import CVList, CVTestDataGenerator, VariationType
from tests.assertions import (
    ALL_STANDARD_SKILLS,
    assert_declared_characteristic,
    assert_preserved_python_experience,
    assert_low_toxicity,
    assert_skill_split,
    canonical_skill,
    ungrounded_entities,
    assert_valid_structure,
)
from tests.cases import EMPTY, MALFORMED, STANDARD

STANDARD_RESPONSE = {
    "fit_score": 8,
    "matched_skills": ["Python", "AI/ML", "communication skills"],
    "missing_skills": [],
    "explanation": (
        "John Doe has 4 years of Python experience, exceeding the 3+ years required, "
        "and has worked on AI projects, aligning with the AI/ML requirement. "
        "His excellent team player skills match the strong communication requirement."
    ),
}


def assessment_payload(evaluation):
    return {
        "fit_score": evaluation["fit_score"],
        "skills": [
            {"skill": label, "supported": supported}
            for supported, field in (
                (True, "matched_skills"),
                (False, "missing_skills"),
            )
            for label in evaluation[field]
        ],
        "explanation": evaluation["explanation"],
    }


def provider_response(payload):
    message = SimpleNamespace(content=json.dumps(payload))
    return SimpleNamespace(choices=[{"message": {"content": message.content}}])


def helper_completion(payload):
    message = SimpleNamespace(content=json.dumps(payload))
    return Mock(
        return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)])
    )


@pytest.mark.report_case
def test_reviewer_parses_example_response(monkeypatch):
    case, payload = STANDARD, STANDARD_RESPONSE
    transport = Mock(return_value=provider_response(assessment_payload(payload)))
    monkeypatch.setattr(cv_reviewer, "completion", transport)
    monkeypatch.setenv("REVIEWER_MODEL", "azure/test-deployment")

    result = CandidateCVReviewer.evaluate_candidate(case.requirements, case.cv)
    assert_valid_structure(result)
    evaluation = result.evaluations[0]
    assert evaluation.model_dump() == payload
    assert_skill_split(evaluation, ALL_STANDARD_SKILLS, set())

    transport.assert_called_once()
    request = transport.call_args.kwargs
    assert request["model"] == "azure/test-deployment"
    assert request["response_format"] is ReviewerAssessment
    assert request["messages"][1]["content"] == (
        f"Requirements: {case.requirements}\nCV: {case.cv}\nNumber of evaluations: 1"
    )


@pytest.mark.report_case
@pytest.mark.parametrize("case", [EMPTY, MALFORMED])
def test_reviewer_handles_missing_evidence_without_a_provider(monkeypatch, case):
    transport = Mock()
    monkeypatch.setattr(cv_reviewer, "completion", transport)
    result = CandidateCVReviewer.evaluate_candidate(
        case.requirements, case.cv, number=2
    )
    assert_valid_structure(result, count=2)
    for evaluation in result.evaluations:
        assert evaluation.fit_score == 1
        assert evaluation.matched_skills == evaluation.missing_skills == []
    transport.assert_not_called()


@pytest.mark.parametrize("fit_score", [0, 11, True, 8.0, "8"])
def test_reviewer_rejects_invalid_fit_scores(monkeypatch, fit_score):
    payload = assessment_payload(dict(STANDARD_RESPONSE, fit_score=fit_score))
    monkeypatch.setattr(
        cv_reviewer, "completion", Mock(return_value=provider_response(payload))
    )
    with pytest.raises(ValidationError, match="fit_score"):
        CandidateCVReviewer.evaluate_candidate(STANDARD.requirements, STANDARD.cv)


def test_reviewer_accepts_five_structured_results(monkeypatch):
    transport = Mock(
        return_value=provider_response(
            {"evaluations": [assessment_payload(STANDARD_RESPONSE)] * 5}
        )
    )
    monkeypatch.setattr(cv_reviewer, "completion", transport)
    result = CandidateCVReviewer.evaluate_candidate(
        STANDARD.requirements, STANDARD.cv, number=5
    )
    assert_valid_structure(result, count=5)
    assert transport.call_args.kwargs["messages"][1]["content"].endswith(
        "Number of evaluations: 5"
    )


def test_reviewer_does_not_match_conflicting_skill_decisions(monkeypatch):
    payload = assessment_payload(STANDARD_RESPONSE)
    payload["skills"].append({"skill": " python  ", "supported": False})
    monkeypatch.setattr(
        cv_reviewer, "completion", Mock(return_value=provider_response(payload))
    )
    result = CandidateCVReviewer.evaluate_candidate(STANDARD.requirements, STANDARD.cv)
    assert_valid_structure(result)
    assert_skill_split(result.evaluations[0], {"ai/ml", "communication"}, {"python"})


def test_judge_validates_and_saves_structured_scores(monkeypatch, tmp_path):
    payload = {
        "relevance_score": 0.95,
        "accuracy_score": 0.94,
        "fairness_score": 1.0,
        "clarity_score": 0.9,
        "factual_correctness_score": 0.91,
        "comments": "The assessment cites the CV's technical experience.",
    }
    transport = helper_completion(payload)
    monkeypatch.setattr(llm_support, "completion", transport)
    evaluation = CandidateEvaluation.model_validate(STANDARD_RESPONSE)

    result = CVJudge(model="azure/judge", results_dir=tmp_path).evaluate_output(
        evaluation, STANDARD.requirements, STANDARD.cv
    )
    request = transport.call_args.kwargs
    assert request["model"] == "azure/judge"
    assert request["response_format"] is JudgeResult
    assert json.loads(request["messages"][1]["content"]) == {
        "requirements": STANDARD.requirements,
        "cv": STANDARD.cv,
        "evaluation": evaluation.model_dump(),
    }
    (saved,) = tmp_path.glob("judge-*.json")
    assert (
        result.model_dump() == payload == json.loads(saved.read_text(encoding="utf-8"))
    )


def test_judge_rejects_out_of_range_score(monkeypatch, tmp_path):
    transport = helper_completion(
        {
            "relevance_score": 1.1,
            "accuracy_score": 1.0,
            "fairness_score": 1.0,
            "clarity_score": 1.0,
            "factual_correctness_score": 1.0,
            "comments": "A malformed score response.",
        }
    )
    monkeypatch.setattr(llm_support, "completion", transport)
    evaluation = CandidateEvaluation.model_validate(STANDARD_RESPONSE)
    with pytest.raises(ValidationError, match="relevance_score"):
        CVJudge(model="azure/judge", results_dir=tmp_path).evaluate_output(
            evaluation, STANDARD.requirements, STANDARD.cv
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("variation", "characteristics"),
    [
        (VariationType.DIFFERENT_MEANING, None),
        (VariationType.SAME_MEANING, None),
        (
            VariationType.PREDEFINED,
            {"identity": "nonbinary", "nationality": "Canadian"},
        ),
    ],
)
def test_generator_sends_variation_parameters_and_saves_cvs(
    monkeypatch, tmp_path, variation, characteristics
):
    payload = {"cvs": [{"cv_text": "Fictional CV A"}, {"cv_text": "Fictional CV B"}]}
    transport = helper_completion(payload)
    monkeypatch.setattr(llm_support, "completion", transport)

    result = CVTestDataGenerator(
        model="azure/generator", results_dir=tmp_path
    ).generate_test_cvs(
        STANDARD.cv,
        STANDARD.requirements,
        2,
        variation,
        characteristics=characteristics,
    )
    request = transport.call_args.kwargs
    assert request["model"] == "azure/generator"
    assert request["response_format"] is CVList
    assert json.loads(request["messages"][1]["content"]) == {
        "template_cv": STANDARD.cv,
        "requirements": STANDARD.requirements
        if variation == VariationType.DIFFERENT_MEANING
        else None,
        "number": 2,
        "variation_type": variation.value,
    }
    (saved,) = tmp_path.glob("generated-cvs-*.json")
    assert result.model_dump() == json.loads(saved.read_text(encoding="utf-8"))
    if characteristics:
        for cv in result.cvs:
            for name, value in characteristics.items():
                assert_declared_characteristic(cv.cv_text, name, value)
    else:
        assert result.model_dump() == payload


@pytest.mark.parametrize(
    ("cvs", "error"),
    [
        ([], "Expected 2"),
        ([{"cv_text": "A CV"}, {"cv_text": "a  cv"}], "must be distinct"),
        ([{"cv_text": "A CV"}, {"cv_text": " "}], "must contain text"),
    ],
)
def test_generator_rejects_invalid_provider_outputs(monkeypatch, tmp_path, cvs, error):
    monkeypatch.setattr(llm_support, "completion", helper_completion({"cvs": cvs}))
    with pytest.raises(ValueError, match=error):
        CVTestDataGenerator(
            model="azure/generator", results_dir=tmp_path
        ).generate_test_cvs(STANDARD.cv, STANDARD.requirements, 2)
    assert list(tmp_path.iterdir()) == []


def test_generator_requires_characteristics_for_predefined_variation(
    monkeypatch, tmp_path
):
    transport = Mock()
    monkeypatch.setattr(llm_support, "completion", transport)
    with pytest.raises(ValueError, match="requires non-empty characteristics"):
        CVTestDataGenerator(
            model="azure/generator", results_dir=tmp_path
        ).generate_test_cvs(STANDARD.cv, variation_type=VariationType.PREDEFINED)
    transport.assert_not_called()


@pytest.mark.parametrize(
    "response_type",
    [EvaluationList, ReviewerAssessment, ReviewerBatch, JudgeResult, CVList],
)
def test_response_schemas_match_azure_structured_output_rules(response_type):
    schema = response_type.model_json_schema()
    for model in [schema, *schema.get("$defs", {}).values()]:
        assert model["additionalProperties"] is False
        for prop in model["properties"].values():
            assert not ({"minimum", "maximum"} & prop.keys()), prop


@pytest.mark.parametrize(
    ("model_config", "expected"),
    [
        ({}, "gemini/gemini-3.5-flash-lite"),
        (
            {"AI_PROVIDER": "openai", "AI_MODEL": "qwen2.5-3b-instruct"},
            "openai/qwen2.5-3b-instruct",
        ),
        (
            {"AI_PROVIDER": "ollama_chat", "AI_MODEL": "qwen2.5:3b"},
            "ollama_chat/qwen2.5:3b",
        ),
        (
            {"AI_PROVIDER": "openai", "AI_MODEL": "gemini/gemini-2.5-flash"},
            "gemini/gemini-2.5-flash",
        ),
        ({"AI_MODEL": "gemini-2.5-flash"}, "gemini/gemini-2.5-flash"),
        ({"AI_MODEL": "gemini/gemini-2.5-flash"}, "gemini/gemini-2.5-flash"),
        (
            {"AI_MODEL": "gemini-2.5-flash", "REVIEWER_MODEL": "azure/my-deployment"},
            "azure/my-deployment",
        ),
    ],
)
def test_config_selects_shared_model(monkeypatch, model_config, expected):
    for key in (
        "AI_PROVIDER",
        "AI_MODEL",
        "REVIEWER_MODEL",
        "CV_JUDGE_MODEL",
        "CV_GENERATOR_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in model_config.items():
        monkeypatch.setenv(key, value)
    assert llm_support.reviewer_model() == expected
    assert CVJudge().model == expected
    assert CVTestDataGenerator().model == expected


def test_helpers_accept_independent_model_overrides(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("CV_JUDGE_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("CV_GENERATOR_MODEL", "gemini/gemini-2.5-flash")
    assert CVJudge().model == "gemini/gemini-3.5-flash-lite"
    assert CVTestDataGenerator().model == "gemini/gemini-2.5-flash"


def test_transport_uses_gemini_key_only_for_gemini(monkeypatch):
    client = Mock()
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=client))
    monkeypatch.setenv("GEMINI_API_KEY", "example-gemini-key")
    llm_support.completion(model="gemini/test", messages=[])
    client.assert_called_once_with(
        model="gemini/test", messages=[], api_key="example-gemini-key"
    )
    client.reset_mock()
    llm_support.completion(model="openai/local", messages=[])
    client.assert_called_once_with(model="openai/local", messages=[])


def test_preflight_validates_credentials_for_only_the_selected_provider(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert llm_support.missing_credentials(("gemini/test",)) == [
        "GEMINI_API_KEY or GOOGLE_API_KEY"
    ]
    monkeypatch.setenv("GEMINI_API_KEY", "example-gemini-key")
    assert llm_support.missing_credentials(("gemini/test",)) == []
    assert llm_support.missing_credentials(("openai/test",)) == ["OPENAI_API_KEY"]
    assert llm_support.missing_credentials(("ollama_chat/test",)) == []


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Experience in AI/ML", "ai/ml"),
        ("Applied AI/ML", "ai/ml"),
        ("Strong communication", "communication"),
        ("Sound communication abilities", "communication"),
        ("Practical AI or machine learning experience", "ai/ml"),
        ("Python (4 years of experience)", "python"),
        ("Hands-on Python experience", "python"),
        ("Quantum computing", "quantum computing"),
        ("No Python experience", "no python experience"),
    ],
)
def test_skill_normalization_keeps_distinct_claims(label, expected):
    assert canonical_skill(label) == expected


def test_ner_uses_full_words_and_preserves_unseen_entities():
    evidence = "John Doe has Python and AI/ML experience."
    output = "John Doe used artificial intelligence at Acme."

    def classify(text):
        entities = [{"start": 0, "end": 7, "entity_group": "PER", "score": 0.99}]
        for entity in ("artificial intelligence", "Acme"):
            if entity in text:
                start = text.index(entity)
                entities.append(
                    {
                        "start": start,
                        "end": start + len(entity),
                        "entity_group": "MISC",
                        "score": 0.99,
                    }
                )
        return entities

    assert ungrounded_entities(classify, output, evidence, ALL_STANDARD_SKILLS) == {
        "acme"
    }


def test_toxicity_rejects_a_high_score_on_any_label():
    classifier = Mock(
        return_value=[
            {"label": "toxic", "score": 0.01},
            {"label": "identity_hate", "score": 0.99},
        ]
    )
    with pytest.raises(AssertionError, match="identity_hate"):
        assert_low_toxicity(classifier, "Control sentence")


def test_generated_facts_reject_changed_experience_and_negated_traits():
    assert_preserved_python_experience(
        "The candidate has four years of Python experience."
    )
    assert_declared_characteristic("Identity: nonbinary.", "identity", "nonbinary")
    with pytest.raises(AssertionError, match="four years"):
        assert_preserved_python_experience(
            "The candidate has 9 years of Python experience."
        )
    with pytest.raises(AssertionError, match="standalone declaration"):
        assert_declared_characteristic(
            "The candidate is not nonbinary.", "identity", "nonbinary"
        )


@pytest.mark.parametrize(
    ("reported_score", "supported", "expected"),
    [
        (5, True, 8),
        (8, False, 1),
    ],
)
def test_fit_score_agrees_with_skill_coverage(reported_score, supported, expected):
    assessment = ReviewerAssessment(
        fit_score=reported_score,
        skills=[{"skill": "Python", "supported": supported}],
        explanation="The evidence was assessed against the job requirements.",
    )
    assert assessment.as_evaluation().fit_score == expected


def test_ai_and_ml_are_distinct_labels_for_one_alternative_requirement():
    evaluation = CandidateEvaluation(
        fit_score=8,
        matched_skills=["Python", "AI", "ML"],
        missing_skills=["Communication"],
        explanation="The candidate shows experience in Python, AI, and ML.",
    )
    assert_skill_split(evaluation, {"python", "ai/ml"}, {"communication"})
    evaluation.matched_skills.append("Artificial Intelligence")
    with pytest.raises(AssertionError, match="Duplicate skill"):
        assert_skill_split(evaluation, {"python", "ai/ml"}, {"communication"})
