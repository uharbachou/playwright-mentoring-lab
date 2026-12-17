# Task 2.2 · RAG testing for SimpleMentorApplication

This lab uses Pytest and Ragas to measure retrieval and answer quality against the course material in `DocumentsDb`. The [assignment](docs/practice.md) lists the required tests and the [architecture guidelines](docs/architecture.md) define the quality targets.

## Project layout

| Path | Contents |
| --- | --- |
| [`docs/`](docs/) | Assignment, architecture, development guidelines, and the supplied Ragas examples. |
| [`docs/data/mentor_app/`](docs/data/mentor_app/) | Mentor application, retriever, and the bundled Chroma `set_ai` database with 15 course documents. |
| [`data/test_suite_dataset.json`](data/test_suite_dataset.json) | Five Ragas-generated questions with reference answers and their source evidence. |
| [`tests/conftest.py`](tests/conftest.py) | `DocumentsDb`, mentor, LiteLLM, MiniLM, and `EvaluationDataset` fixtures. |
| [`tests/test_mentor_ragas.py`](tests/test_mentor_ragas.py) | Metric assertions and the full evaluation export. |
| [`results/`](results/) | Pytest report, baseline and final scores, and the inputs and responses from both evaluations. |
| [`.env.example`](.env.example) | Local model settings for `llama-server`. |

## Run locally

From the repository root, enter `task2_2` and install the test dependencies with Python 3.13.

```sh
cd task2_2
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
cp -n .env.example .env
```

Install `llama-server` and download the `Q4_K_M` model file. Start this server in a separate terminal. [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Qwen model files](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/main)

```sh
llama-server --model /path/to/qwen2.5-3b-instruct-q4_k_m.gguf \
  --alias qwen2.5-3b-instruct --host 127.0.0.1 --port 18497 \
  --ctx-size 16384 --device none --n-gpu-layers 0 --parallel 1 \
  --threads 6 --threads-batch 6 --temp 0.1 --api-key task2-local --no-webui
```

The local configuration sends mentor and judge requests through LiteLLM to Qwen on `localhost`. The `openai/` prefix selects the OpenAI-compatible protocol. MiniLM downloads from Hugging Face on first use and computes embeddings locally. The first run may take several minutes on CPU.

Run all assertions and export the analysis files.

```sh
.venv/bin/python -m pytest tests -v --tb=short --junitxml=reports/pytest.xml
```

Pytest writes the execution report to `reports/pytest.xml`. The full evaluation test writes `reports/ragas-results.csv` and `reports/evaluation-dataset.json` with the questions, fresh mentor answers, retrieved excerpts, and references. The CSV also contains the scores. Pass `--report-dir=path` to change the artifact directory.

## Dataset and scores

On a normal run the `dataset` fixture reads the cached questions, calls the mentor for fresh responses, and returns a Ragas `EvaluationDataset`. The test session uses a temporary copy of the bundled Chroma database. The retrieval metrics score the ranked source excerpts returned by `DocumentsRetriever`.

Use `--regenerate-dataset` to generate five new questions and references using `TestsetGenerator`, or `--dataset-cache=path/to/cache.json` to use a separate cache. Generation uses MiniLM to select dissimilar sources and uses the stored course topics and keywords to guide synthesis.

| Required metric | Test | Median target |
| --- | --- | --- |
| Faithfulness | `test_faithfulness` | `> 0.60` |
| Answer Relevancy | `test_answer_relevancy` | `> 0.60` |
| Context Recall | `test_context_recall` | `> 0.60` |
| Semantic Similarity | `test_semantic_similarity` | `> 0.70` |
| Answer Accuracy | `test_answer_accuracy` | `> 0.60` |

The suite also checks Context Precision and Factual Correctness in F1, precision, and recall modes. Each threshold uses all five scores, and a missing score fails the corresponding test. Ragas labels Answer Relevancy as `answer_relevancy` and Answer Accuracy as `nv_accuracy` in the CSV.

`EVALUATOR_MODEL` can select a separate LiteLLM model for judging and test-set generation. Use `RAGAS_JSON_SCHEMA=1` with endpoints that support OpenAI-compatible JSON Schema for the Answer Relevancy judge. `RAGAS_MAX_WORKERS` defaults to `1` for the single-slot local server.

The final run reuses the five cached questions and references. The CSV pairs each baseline score with the final score and includes the mentor's final answer. The evaluation datasets record the mentor's answers, retrieved excerpts, and reference material for each run. [Pytest report](results/pytest-report.txt) · [Per-question comparison](results/metric-scores.csv) · [Final evaluation dataset](results/evaluation-dataset.json) · [Baseline evaluation dataset](results/baseline-evaluation-dataset.json)

The EPAM DIAL run uses GPT-4.1 mini for the mentor and judge. Its report compares medians against the final local Qwen run. [Initial DIAL report and artifacts](results/dial/report.md) · [DIAL results after the mentor prompt revision](results/dial/revised-prompt/report.md)
