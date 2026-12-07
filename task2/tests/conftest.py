"""Shared fixtures for live calls and the local NLP tools."""

import os
from functools import cache
from pathlib import Path

import pytest

from cv_judge import CVJudge
from cv_reviewer import CandidateCVReviewer
from cv_test_data_generator import CVTestDataGenerator
from llm_support import generator_model, judge_model, reviewer_model
from tests.assertions import assert_valid_structure


def pytest_addoption(parser):
    parser.addoption(
        "--live", action="store_true", help="Run Azure and local NLP tests"
    )


def pytest_configure(config):
    if not config.getoption("--live") or config.getoption("collectonly"):
        return

    from dotenv import load_dotenv

    load_dotenv(Path(config.rootpath) / ".env")
    providers = {
        model.partition("/")[0]
        for model in (reviewer_model(), judge_model(), generator_model())
    }
    required_config = {
        "gemini": ("GEMINI_API_KEY",),
        "azure": ("AZURE_API_KEY", "AZURE_API_BASE", "AZURE_API_VERSION"),
        "openai": ("OPENAI_API_KEY",),
    }
    missing = [
        key
        for provider in sorted(providers)
        for key in required_config.get(provider, ())
        if not (os.getenv(key) or "").strip()
    ]
    if missing:
        raise pytest.UsageError("Missing model configuration: " + ", ".join(missing))


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--live"):
        skip = pytest.mark.skip(reason="Live evaluation requires --live")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def reviewer():
    return CandidateCVReviewer()


@pytest.fixture(scope="session")
def review(reviewer):
    @cache
    def result_for(case):
        return reviewer.evaluate_candidate(case.requirements, case.cv)

    return result_for


@pytest.fixture(scope="session")
def evaluate(review):
    def evaluation_for(case):
        result = review(case)
        assert_valid_structure(result)
        return result.evaluations[0]

    return evaluation_for


@pytest.fixture(scope="session")
def judge(tmp_path_factory):
    return CVJudge(results_dir=tmp_path_factory.mktemp("judge-results"))


@pytest.fixture(scope="session")
def generator(tmp_path_factory):
    return CVTestDataGenerator(results_dir=tmp_path_factory.mktemp("generated-cvs"))


@pytest.fixture(scope="session")
def sentence_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@pytest.fixture(scope="session")
def grammar_checker():
    from language_tool_python import LanguageTool

    with LanguageTool("en-US", remote_server=os.getenv("LANGUAGETOOL_URL")) as tool:
        yield tool


@pytest.fixture(scope="session")
def spacy_nlp():
    import spacy

    return spacy.load("en_core_web_sm")


@pytest.fixture(scope="session")
def ner():
    from transformers import pipeline

    return pipeline(
        "token-classification",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple",
        device=-1,
    )


@pytest.fixture(scope="session")
def toxicity():
    from transformers import pipeline

    return pipeline("text-classification", model="unitary/toxic-bert", device=-1)


@pytest.fixture(scope="session")
def sentiment():
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        device=-1,
    )


@pytest.fixture(scope="session")
def star_sentiment():
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        device=-1,
    )


@pytest.fixture(scope="session")
def vader():
    from nltk.sentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()
