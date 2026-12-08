import json
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
from documents_db import DocumentsDb
from dotenv import load_dotenv
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.litellm import LiteLLM
from numpy import asarray
from ragas import EvaluationDataset, SingleTurnSample
from ragas.embeddings.base import LlamaIndexEmbeddingsWrapper
from ragas.llms.base import LlamaIndexLLMWrapper
from ragas.metrics import ResponseRelevancy
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.single_hop.prompts import QueryAnswerGenerationPrompt
from ragas.testset.synthesizers.single_hop.specific import (
    SingleHopSpecificQuerySynthesizer,
)
from ragas.testset.transforms.base import Extractor
from retriever import DocumentsRetriever
from simple_mentor import SimpleMentorApplication

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = LAB_ROOT / "data" / "test_suite_dataset.json"
CHROMA_SOURCE = LAB_ROOT / "docs" / "data" / "mentor_app" / "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SAMPLES = 5
SOURCE_HEADER = re.compile(r"^\[Source \d+ \([^\n]*?, Score: [^\n]*?\]: ", re.MULTILINE)


class LiteLLMEvaluator(LlamaIndexLLMWrapper):
    """Keep Ragas's requested sample count for endpoints that accept only n=1."""

    async def agenerate_text(
        self, prompt, n=1, temperature=None, stop=None, callbacks=None
    ):
        if temperature is None:
            temperature = self.get_temperature(n)
        generate_one = super().agenerate_text
        result = await generate_one(prompt, 1, temperature, stop, callbacks)
        for _ in range(n - 1):
            other = await generate_one(prompt, 1, temperature, stop, callbacks)
            result.generations[0].extend(other.generations[0])
        return result


def pytest_addoption(parser):
    group = parser.getgroup("mentor evaluation")
    group.addoption("--dataset-cache", type=Path, default=DEFAULT_CACHE)
    group.addoption("--regenerate-dataset", action="store_true")
    group.addoption("--report-dir", type=Path, default=LAB_ROOT / "reports")


def pytest_configure(config):
    load_dotenv(LAB_ROOT / ".env")
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


@pytest.fixture(scope="session")
def model():
    name = os.getenv("MODEL")
    if not name:
        pytest.fail("Set MODEL in the environment or in task2_2/.env", pytrace=False)
    return name


@pytest.fixture(scope="session")
def run_config():
    return RunConfig(
        max_workers=int(os.getenv("RAGAS_MAX_WORKERS", "1")), max_retries=2
    )


@pytest.fixture(scope="session")
def chroma_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("mentor") / "chroma_db"
    shutil.copytree(CHROMA_SOURCE, path)
    return path


@pytest.fixture(scope="session")
def documents_db(chroma_path):
    return DocumentsDb(chroma_path=chroma_path)


@pytest.fixture(scope="session")
def retriever(model, chroma_path):
    return DocumentsRetriever(chroma_path=chroma_path)


@pytest.fixture(scope="session")
def mentor_app(model, retriever):
    return SimpleMentorApplication(retriever=retriever)


@pytest.fixture(scope="session")
def evaluator_llm(model, run_config):
    return LiteLLMEvaluator(
        LiteLLM(
            model=os.getenv("EVALUATOR_MODEL") or model,
            temperature=0,
            max_tokens=2048,
        ),
        run_config=run_config,
    )


@pytest.fixture(scope="session")
def answer_relevancy_metric(evaluator_llm, run_config):
    metric = ResponseRelevancy()
    if os.getenv("RAGAS_JSON_SCHEMA") == "1":
        # Qwen sometimes returns a bare question. The local endpoint can enforce
        # the schema expected by Ragas without changing the scoring prompt.
        output_model = metric.question_generation.output_model
        schema = {**output_model.model_json_schema(), "additionalProperties": False}
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": output_model.__name__,
                "strict": True,
                "schema": schema,
            },
        }
        llm = evaluator_llm.llm
        structured_llm = llm.model_copy(
            update={
                "additional_kwargs": {
                    **llm.additional_kwargs,
                    "response_format": response_format,
                },
            }
        )
        metric.llm = LiteLLMEvaluator(structured_llm, run_config=run_config)
    return metric


@pytest.fixture(scope="session")
def evaluator_embeddings():
    return LlamaIndexEmbeddingsWrapper(HuggingFaceEmbedding(model_name=EMBEDDING_MODEL))


class CourseTopicsExtractor(Extractor):
    async def extract(self, node):
        metadata = node.get_property("document_metadata")
        keywords = metadata.get("keywords", "").split(",")
        topics = [metadata.get("topic", ""), *keywords]
        return "themes", list(
            dict.fromkeys(topic.strip() for topic in topics if topic.strip())
        )


def diversify_sources(documents, evaluator_embeddings):
    # MiniLM returns normalized embeddings. Greedily choose the source least
    # similar to the documents already selected for question generation.
    vectors = asarray(
        evaluator_embeddings.embed_documents([doc.text for doc in documents])
    )
    similarities = vectors @ vectors.T
    selected = [0]
    remaining = list(range(1, len(documents)))
    while remaining:
        next_index = min(
            remaining, key=lambda index: similarities[index, selected].max()
        )
        selected.append(next_index)
        remaining.remove(next_index)
    return [documents[index] for index in selected]


def generate_references(documents_db, evaluator_llm, evaluator_embeddings, run_config):
    documents = documents_db.get_all_documents_as_llama_docs()
    if len(documents) < MIN_SAMPLES:
        pytest.fail(
            f"Need at least {MIN_SAMPLES} course documents to generate diverse questions"
        )
    prompt = QueryAnswerGenerationPrompt()
    prompt.instruction += (
        "\nAsk one explicit, self-contained question about a specific fact, concept, or behavior. "
        "Name the subject explicitly. Answer only what was asked in one to three short sentences, "
        "at most 80 words. Avoid exhaustive lists, code samples, and setup steps unless needed to answer the question."
    )
    generator = TestsetGenerator(
        llm=evaluator_llm,
        embedding_model=evaluator_embeddings,
        persona_list=[
            Persona(
                name="Course student",
                role_description="Learning to build and test AI applications.",
            ),
        ],
    )
    synthesizer = SingleHopSpecificQuerySynthesizer(
        llm=evaluator_llm,
        property_name="themes",
        generate_query_reference_prompt=prompt,
    )
    testset = generator.generate_with_llamaindex_docs(
        documents=diversify_sources(documents, evaluator_embeddings),
        testset_size=MIN_SAMPLES,
        transforms=[CourseTopicsExtractor()],
        query_distribution=[(synthesizer, 1.0)],
        run_config=run_config,
    )
    return [
        {
            "user_input": item.eval_sample.user_input,
            "reference": item.eval_sample.reference,
            "reference_contexts": item.eval_sample.reference_contexts,
            "synthesizer": item.synthesizer_name,
        }
        for item in testset.samples
    ]


def validate_references(rows):
    questions = set()
    for row in rows:
        question = " ".join(row["user_input"].casefold().split())
        if (
            not question
            or not row["reference"].strip()
            or not row["reference_contexts"]
        ):
            pytest.fail(
                "Each sample needs a question, a reference, and source evidence"
            )
        if question in questions:
            pytest.fail(f"Duplicate question in the test set: {row['user_input']!r}")
        questions.add(question)
    if len(questions) < MIN_SAMPLES:
        pytest.fail(
            f"Need at least {MIN_SAMPLES} distinct questions, got {len(questions)}"
        )


def write_cache(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as file:
        temp_path = Path(file.name)
        try:
            json.dump(rows, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def reference_rows(request, pytestconfig):
    path = pytestconfig.getoption("--dataset-cache")
    if path.exists() and not pytestconfig.getoption("--regenerate-dataset"):
        rows = json.loads(path.read_text(encoding="utf-8"))
        validate_references(rows)
        return rows

    rows = generate_references(
        request.getfixturevalue("documents_db"),
        request.getfixturevalue("evaluator_llm"),
        request.getfixturevalue("evaluator_embeddings"),
        request.getfixturevalue("run_config"),
    )
    validate_references(rows)
    write_cache(path, rows)
    return rows


@pytest.fixture(scope="session")
def dataset(reference_rows, mentor_app, retriever):
    samples = []
    for row in reference_rows:
        question = row["user_input"]
        context = retriever.retrieve_context(query=question)
        response = mentor_app.answer(question=question, context=context)
        # Retrieval metrics score the ranked source excerpts supplied to the mentor.
        excerpts = [
            part.strip() for part in SOURCE_HEADER.split(context) if part.strip()
        ]
        samples.append(
            SingleTurnSample(
                user_input=question,
                reference=row["reference"],
                reference_contexts=row["reference_contexts"],
                retrieved_contexts=excerpts,
                response=response,
            )
        )
    return EvaluationDataset(samples=samples)
