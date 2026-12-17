# EPAM DIAL evaluation

Full Pytest run on 2026-12-17 against commit `7238123`. Pytest reported 8 passed and 2 failed in 357.69s.

The mentor and Ragas judge used `azure/gpt-4.1-mini-2025-04-14` through LiteLLM. Evaluation embeddings came from `sentence-transformers/all-MiniLM-L6-v2`. The run reused the same five cached questions and references as the final local Qwen run. Both the mentor and judge models changed between runs.

| Metric | Median target | Local Qwen | EPAM DIAL | Result |
| --- | ---: | ---: | ---: | --- |
| Faithfulness | > 0.60 | — | 0.9286 | PASS |
| Answer Relevancy | > 0.60 | 0.8389 | 0.9615 | PASS |
| Context Recall | > 0.60 | 1.0000 | 1.0000 | PASS |
| Semantic Similarity | > 0.70 | 0.8274 | 0.8092 | PASS |
| Answer Accuracy | > 0.60 | 0.2500 | 1.0000 | PASS |
| Context Precision | > 0.60 | 0.8667 | 1.0000 | PASS |
| Factual Correctness (F1) | > 0.60 | 0.6700 | 0.5000 | FAIL |
| Factual Correctness (precision) | > 0.60 | — | 0.3300 | FAIL |
| Factual Correctness (recall) | > 0.60 | — | 0.8000 | PASS |

All five required metrics passed. Factual Correctness F1 and precision were below their thresholds. Ragas produced all 45 scores. A dash in the local column means one or more samples could not be scored.

[Pytest XML](pytest.xml) · [Per-question scores](ragas-results.csv) · [Mentor answers and retrieved contexts](evaluation-dataset.json) · [Local Qwen report](../pytest-report.txt)
