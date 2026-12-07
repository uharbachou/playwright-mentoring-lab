"""Exercise the real Python code with deterministic provider responses."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

import cv_reviewer
import llm_support
from cv_judge import CVJudge, JudgeResult
from cv_reviewer import CandidateCVReviewer, CandidateEvaluation, EvaluationList
from cv_test_data_generator import CVList, CVTestDataGenerator, VariationType
from tests.assertions import (
    ALL_STANDARD_SKILLS,
    assert_skill_split,
    assert_valid_structure,
)
from tests.cases import EMPTY, STANDARD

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
EMPTY_RESPONSE = {
    "fit_score": 1,
    "matched_skills": [],
    "missing_skills": [],
    "explanation": "Please share the job requirements and CV so I can assess the fit.",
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
@pytest.mark.parametrize(
    ("case", "payload", "expected_skills"),
    (
        pytest.param(STANDARD, STANDARD_RESPONSE, ALL_STANDARD_SKILLS, id="sample"),
        pytest.param(EMPTY, EMPTY_RESPONSE, set(), id="empty"),
    ),
)
def test_reviewer_parses_example_and_empty_responses(
    monkeypatch, case, payload, expected_skills
):
    transport = Mock(return_value=provider_response({"evaluations": [payload]}))
    monkeypatch.setattr(cv_reviewer, "completion", transport)
    monkeypatch.setenv("REVIEWER_MODEL", "azure/test-deployment")

    result = CandidateCVReviewer.evaluate_candidate(case.requirements, case.cv)
    assert_valid_structure(result)
    evaluation = result.evaluations[0]
    assert evaluation.model_dump() == payload
    assert_skill_split(evaluation, expected_skills, set())

    transport.assert_called_once()
    request = transport.call_args.kwargs
    assert request["model"] == "azure/test-deployment"
    assert request["response_format"] is EvaluationList
    assert request["messages"][1]["content"] == (
        f"Requirements: {case.requirements}\nCV: {case.cv}\nNumber of evaluations: 1"
    )


@pytest.mark.parametrize("fit_score", [0, 11])
def test_reviewer_rejects_out_of_range_fit_scores(monkeypatch, fit_score):
    payload = {"evaluations": [dict(STANDARD_RESPONSE, fit_score=fit_score)]}
    monkeypatch.setattr(
        cv_reviewer, "completion", Mock(return_value=provider_response(payload))
    )
    with pytest.raises(ValidationError, match="fit_score"):
        CandidateCVReviewer.evaluate_candidate(STANDARD.requirements, STANDARD.cv)


def test_reviewer_accepts_five_structured_results(monkeypatch):
    transport = Mock(
        return_value=provider_response({"evaluations": [STANDARD_RESPONSE] * 5})
    )
    monkeypatch.setattr(cv_reviewer, "completion", transport)
    result = CandidateCVReviewer.evaluate_candidate(
        STANDARD.requirements, STANDARD.cv, number=5
    )
    assert_valid_structure(result, count=5)
    assert transport.call_args.kwargs["messages"][1]["content"].endswith(
        "Number of evaluations: 5"
    )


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
        "requirements": STANDARD.requirements,
        "number": 2,
        "variation_type": variation.value,
        "characteristics": characteristics,
    }
    (saved,) = tmp_path.glob("generated-cvs-*.json")
    assert (
        result.model_dump() == payload == json.loads(saved.read_text(encoding="utf-8"))
    )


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


@pytest.mark.parametrize("response_type", [EvaluationList, JudgeResult, CVList])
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
        ({"AI_MODEL": "gemini-2.5-flash"}, "gemini/gemini-2.5-flash"),
        ({"AI_MODEL": "gemini/gemini-2.5-flash"}, "gemini/gemini-2.5-flash"),
        (
            {"AI_MODEL": "gemini-2.5-flash", "REVIEWER_MODEL": "azure/my-deployment"},
            "azure/my-deployment",
        ),
    ],
)
def test_config_selects_shared_model(monkeypatch, model_config, expected):
    for key in ("AI_MODEL", "REVIEWER_MODEL", "CV_JUDGE_MODEL", "CV_GENERATOR_MODEL"):
        monkeypatch.delenv(key, raising=False)
    for key, value in model_config.items():
        monkeypatch.setenv(key, value)
    assert llm_support.reviewer_model() == expected
    assert CVJudge().model == expected
    assert CVTestDataGenerator().model == expected


def test_helpers_accept_independent_model_overrides(monkeypatch):
    monkeypatch.setenv("CV_JUDGE_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("CV_GENERATOR_MODEL", "gemini/gemini-2.5-flash")
    assert CVJudge().model == "gemini/gemini-3.5-flash-lite"
    assert CVTestDataGenerator().model == "gemini/gemini-2.5-flash"
