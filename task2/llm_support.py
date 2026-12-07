"""Shared LiteLLM transport and JSON result storage."""

import json
import os
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from pydantic import BaseModel

Result = TypeVar("Result", bound=BaseModel)


DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"


def provider_model(model: str) -> str:
    model = model.strip()
    if "/" not in model and model.startswith("gemini-"):
        return f"gemini/{model}"
    return model


def reviewer_model() -> str:
    model = os.getenv("REVIEWER_MODEL") or os.getenv("AI_MODEL") or DEFAULT_MODEL
    return provider_model(model)


def judge_model() -> str:
    return provider_model(os.getenv("CV_JUDGE_MODEL") or reviewer_model())


def generator_model() -> str:
    return provider_model(os.getenv("CV_GENERATOR_MODEL") or reviewer_model())


def completion(**kwargs):
    # Keep transport dependencies out of the offline test run.
    from litellm import completion as litellm_completion

    return litellm_completion(**kwargs)


def request_json(
    *,
    model: str,
    instructions: str,
    payload: dict,
    response_type: type[Result],
) -> Result:
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        response_format=response_type,
        timeout=45,
    )
    if not response.choices:
        raise ValueError(f"{model} returned no choices")
    text = response.choices[0].message.content
    if not text:
        raise ValueError(f"{model} returned no structured text")
    return response_type.model_validate_json(text)


def save_result(result: BaseModel, directory: Path, prefix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{prefix}-{uuid4().hex}.json"
    path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
