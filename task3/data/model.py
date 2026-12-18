"""One EPAM DIAL connection configuration for LangChain and Phoenix."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from langchain_openai import AzureChatOpenAI

_env = dotenv_values(Path(__file__).resolve().parents[1] / ".env")


def setting(name):
    return os.getenv(name, _env.get(name))


def model_options(evaluator=False):
    model = (setting("EVALUATOR_MODEL") if evaluator else None) or setting("MODEL")
    if not model or not model.startswith("azure/") or not model.removeprefix("azure/"):
        raise ValueError("Set the DIAL model as azure/<deployment> in task3/.env")
    deployment = model.removeprefix("azure/")
    for key in ("AZURE_API_BASE", "AZURE_API_VERSION", "AZURE_API_KEY"):
        if not setting(key):
            raise ValueError(f"Set {key} in task3/.env or the environment")
    return dict(
        model=deployment,
        azure_deployment=deployment,
        azure_endpoint=setting("AZURE_API_BASE"),
        api_version=setting("AZURE_API_VERSION"),
        api_key=setting("AZURE_API_KEY"),
    )


@lru_cache
def chat_model(evaluator=False):
    return AzureChatOpenAI(**model_options(evaluator), base_url=None, temperature=0, timeout=60)
