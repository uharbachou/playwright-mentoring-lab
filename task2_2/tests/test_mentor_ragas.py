import json
import math
from statistics import median

import pytest
from ragas import evaluate
from ragas.metrics import (
    AnswerAccuracy,
    FactualCorrectness,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    SemanticSimilarity,
)
from ragas.metrics.base import ModeMetric


@pytest.fixture(scope="session")
def evaluation_results(
    dataset, evaluator_llm, evaluator_embeddings, answer_relevancy_metric, run_config
):
    return evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            answer_relevancy_metric,
            LLMContextRecall(),
            SemanticSimilarity(),
            AnswerAccuracy(),
            LLMContextPrecisionWithReference(),
            FactualCorrectness(mode="f1"),
            FactualCorrectness(mode="precision"),
            FactualCorrectness(mode="recall"),
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )


def assert_median(results, metric, threshold):
    name = (
        f"{metric.name}(mode={metric.mode})"
        if isinstance(metric, ModeMetric)
        else metric.name
    )
    scores = results[name]
    missing = [
        index for index, score in enumerate(scores, 1) if not math.isfinite(score)
    ]
    assert not missing, f"{name} did not score samples {missing}. Scores: {scores}"
    actual = median(scores)
    assert actual > threshold, (
        f"{name} median {actual:.4f} must exceed {threshold}. Scores: {scores}"
    )


def test_faithfulness(evaluation_results):
    assert_median(evaluation_results, Faithfulness(), 0.6)


def test_answer_relevancy(evaluation_results, answer_relevancy_metric):
    assert_median(evaluation_results, answer_relevancy_metric, 0.6)


def test_context_recall(evaluation_results):
    assert_median(evaluation_results, LLMContextRecall(), 0.6)


def test_semantic_similarity(evaluation_results):
    assert_median(evaluation_results, SemanticSimilarity(), 0.7)


def test_answer_accuracy(evaluation_results):
    assert_median(evaluation_results, AnswerAccuracy(), 0.6)


def test_context_precision(evaluation_results):
    assert_median(evaluation_results, LLMContextPrecisionWithReference(), 0.6)


@pytest.mark.parametrize("mode", ["f1", "precision", "recall"])
def test_factual_correctness(evaluation_results, mode):
    assert_median(evaluation_results, FactualCorrectness(mode=mode), 0.6)


def test_full_evaluation(evaluation_results, dataset, pytestconfig):
    report_dir = pytestconfig.getoption("--report-dir")
    report_dir.mkdir(parents=True, exist_ok=True)
    evaluation_results.to_pandas().to_csv(report_dir / "ragas-results.csv", index=False)
    (report_dir / "evaluation-dataset.json").write_text(
        json.dumps(dataset.to_list(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
