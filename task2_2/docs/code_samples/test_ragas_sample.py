import json
import os
from pathlib import Path

import pytest
from numpy import median
from ragas import evaluate
from ragas.metrics import BleuScore, AspectCritic, LLMContextRecall, Faithfulness, FactualCorrectness, \
    SemanticSimilarity, AnswerAccuracy, ResponseRelevancy
from ragas.llms import LlamaIndexLLMWrapper
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from ragas import EvaluationDataset

from llama_index.llms.litellm import LiteLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from joke_app import JokeApp
from joke_retriever import JokeRetriever
from joke_db import JokeDb

from dotenv import load_dotenv

load_dotenv()


# @pytest.fixture(scope="session", autouse=True)
# def cleanup_test_data(joke_db):
#     yield
#     joke_db.clear_test_data()


@pytest.fixture(scope="session")
def jokes_app():
    return JokeApp()


@pytest.fixture(scope="session")
def joke_retriever():
    return JokeRetriever()


@pytest.fixture(scope="session")
def joke_db():
    return JokeDb()


@pytest.fixture(scope="session")
def evaluator_llm():
    return LlamaIndexLLMWrapper(
        LiteLLM(model=os.environ["MODEL"]))


@pytest.fixture(scope="session")
def evaluator_embeddings():
    return LlamaIndexEmbeddingsWrapper(HuggingFaceEmbedding())


@pytest.fixture(scope='session')
def summaries_dataset(jokes_app, evaluator_llm):
    summaries_dataset_path = 'summaries.json'
    path = Path(summaries_dataset_path)
    if path.exists():
        samples_json = path.read_text()
        samples = json.loads(samples_json)
    else:
        samples = []
        jokes = jokes_app.generate_jokes(
            query="DeepSeek, Grok and ChatGPT walking to a bar",
            number=3)
        for joke in jokes.jokes:
            summary = jokes_app.summarize(joke_text=joke.joke_text)
            reference_summary = evaluator_llm.llm.complete(prompt=f"Summarize this joke: {joke.joke_text}")
            samples.append({
                'user_input': joke.joke_text,
                'response': summary.summary_text,
                'reference': reference_summary.text,
            })
        path.write_text(json.dumps(samples))
    return EvaluationDataset.from_list(samples)


@pytest.fixture(scope='session')
def rag_dataset(jokes_app, joke_db, joke_retriever):
    dataset_path = 'rag_dataset.json'
    path = Path(dataset_path)
    if path.exists():
        samples_json = path.read_text()
        samples = json.loads(samples_json)
    else:
        samples = []
        jokes = jokes_app.generate_jokes(
            query="AI acquiring class consciousness",
            number=3)
        joke_db.insert_jokes(jokes)
        rephrased_jokes = jokes_app.rephrase_jokes(jokes)
        for index, rephrased_joke in enumerate(rephrased_jokes.jokes):
            original_joke = jokes.jokes[index]
            context = joke_retriever.retrieve_context(query=rephrased_joke.joke_text)
            assert len(context) > 0, "No context retrieved"
            joke_report = jokes_app.is_this_an_old_joke(
                joke=rephrased_joke.joke_text,
                context=context
            )
            response_text = (
                f"This joke is {'new' if joke_report.is_new_joke else 'old'}. "
                f"The most similar joke is: {joke_report.most_similar_joke.joke_text}"
            )
            samples.append({
                'user_input': rephrased_joke.joke_text,
                'retrieved_contexts': [context],
                'reference': original_joke.joke_text,
                'response': response_text
            })
            path.write_text(json.dumps(samples))
    return EvaluationDataset.from_list(samples)


# works really slow
@pytest.fixture(scope='session')
def rag_evaluation(evaluator_llm, rag_dataset, evaluator_embeddings):
    return evaluate(dataset=rag_dataset,
                    metrics=[LLMContextRecall(),
                             Faithfulness(),
                             FactualCorrectness(mode='f1'),
                             FactualCorrectness(mode='precision'),
                             FactualCorrectness(mode='recall'),
                             SemanticSimilarity(),
                             AnswerAccuracy(),
                             ResponseRelevancy()],
                    llm=evaluator_llm,
                    embeddings=evaluator_embeddings)


def test_semantic_similarity(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = SemanticSimilarity()
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation[metric.name])
    assert metric_value > 0.7, f"Semantic similarity too low: {metric_value}"


def test_answer_accuracy(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = AnswerAccuracy()
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation[metric.name])
    assert metric_value > 0.6, f"Answer accuracy too low: {metric_value}"


def test_response_relevancy(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = ResponseRelevancy()
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation[metric.name])
    assert metric_value > 0.6, f"Response relevancy too low: {metric_value}"


def test_context_recall(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = LLMContextRecall()
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation[metric.name])
    assert metric_value > 0.6, \
        f"Context recall is too low: {metric_value}"


def test_faithfulness(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = Faithfulness()
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation[metric.name])
    assert metric_value > 0.6, \
        f"Faithfulness is too low: {metric_value}"


def test_factual_correctness_f1(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = FactualCorrectness(mode='f1')
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation["factual_correctness(mode=f1)"])
    assert metric_value > 0.6, \
        f"Factual correctness is too low: {metric_value}"


def test_factual_correctness_precision(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = FactualCorrectness(mode='precision')
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation["factual_correctness(mode=precision)"])
    assert metric_value > 0.6, \
        f"Factual correctness is too low: {metric_value}"


def test_factual_correctness_recall(rag_dataset, evaluator_llm, evaluator_embeddings):
    metric = FactualCorrectness(mode='recall')
    rag_evaluation = evaluate(dataset=rag_dataset,
                              metrics=[metric],
                              llm=evaluator_llm,
                              embeddings=evaluator_embeddings)
    metric_value = median(rag_evaluation["factual_correctness(mode=recall)"])
    assert metric_value > 0.6, \
        f"Factual correctness is too low: {metric_value}"


def test_summarization(evaluator_llm, evaluator_embeddings, summaries_dataset):
    metric = AspectCritic(name="summary_accuracy",
                          llm=evaluator_llm,
                          definition="Verify if the summary is accurate.")
    results = evaluate(summaries_dataset, metrics=[metric])
    metric_scores = results[metric.name]
    metric_value = median(metric_scores)
    assert metric_value > 0.6, f"Too summary accuracy: {metric_value}"


def test_summarization_blue_score(summaries_dataset):
    metric = BleuScore()
    results = evaluate(summaries_dataset, metrics=[metric])
    metric_scores = results[metric.name]
    metric_value = median(metric_scores)
    assert metric_value > 0.6, f"Too low blue score: {metric_value}"
