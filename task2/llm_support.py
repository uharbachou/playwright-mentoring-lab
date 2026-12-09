"""Shared LiteLLM transport and JSON result storage."""

import json
import os
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from pydantic import BaseModel

Result = TypeVar("Result", bound=BaseModel)


DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"
DEFAULT_JUDGE_MODEL = "gemini/gemini-3.8-flash"


def provider_model(model: str) -> str:
    model = model.strip()
    if "/" in model:
        return model
    provider = os.getenv("AI_PROVIDER", "").strip()
    if not provider and model.startswith("gemini-"):
        provider = "gemini"
    return f"{provider}/{model}" if provider else model


def reviewer_model() -> str:
    model = os.getenv("REVIEWER_MODEL") or os.getenv("AI_MODEL") or DEFAULT_MODEL
    return provider_model(model)


def judge_model() -> str:
    return provider_model(os.getenv("CV_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL)


def generator_model() -> str:
    return provider_model(os.getenv("CV_GENERATOR_MODEL") or reviewer_model())


def missing_credentials(models: tuple[str, ...]) -> list[str]:
    requirements = {
        "gemini": (("GEMINI_API_KEY", "GOOGLE_API_KEY"),),
        "azure": (
            ("AZURE_API_KEY", "AZURE_AD_TOKEN"),
            ("AZURE_API_BASE",),
            ("AZURE_API_VERSION",),
        ),
        "openai": (("OPENAI_API_KEY",),),
        "anthropic": (("ANTHROPIC_API_KEY",),),
    }
    providers = {model.partition("/")[0] for model in models}
    return [
        " or ".join(names)
        for provider in sorted(providers)
        for names in requirements.get(provider, ())
        if not any(os.getenv(name, "").strip() for name in names)
    ]


def completion(**kwargs):
    # Keep transport dependencies out of the offline test run.
    from litellm import completion as litellm_completion

    if kwargs["model"].startswith("gemini/") and not kwargs.get("api_key"):
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if key:
            kwargs["api_key"] = key
    return litellm_completion(**kwargs)


def request_json(
    *,
    model: str,
    instructions: str,
    payload: dict,
    response_type: type[Result],
    api_base: str | None = None,
    timeout: int = 45,
) -> Result:
    connection = {"api_base": api_base} if api_base else {}
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        response_format=response_type,
        timeout=timeout,
        **connection,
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
