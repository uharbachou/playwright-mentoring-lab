# EPAM DIAL evaluation after the mentor prompt revision

Pytest reported 8 passed and 2 failed in 354.56s.
The run on 2026-12-17 used commit `ce44393` with the revised mentor prompt. Mentor source blob `43a4e7e4bcc72e76d895a69627b20d78e4b984a7`.

Both EPAM DIAL runs used GPT-4.1 mini for the mentor and Ragas judge, MiniLM for embeddings, and the same five questions, references, and retrieved passages. The mentor prompt was the only source code change.

| Metric | Median target | Previous DIAL | Revised prompt | Result |
| --- | ---: | ---: | ---: | --- |
| Faithfulness | > 0.60 | 0.9286 | 0.9565 | PASS |
| Answer Relevancy | > 0.60 | 0.9615 | 0.8691 | PASS |
| Context Recall | > 0.60 | 1.0000 | 1.0000 | PASS |
| Semantic Similarity | > 0.70 | 0.8092 | 0.8639 | PASS |
| Answer Accuracy | > 0.60 | 1.0000 | 1.0000 | PASS |
| Context Precision | > 0.60 | 1.0000 | 1.0000 | PASS |
| Factual Correctness (F1) | > 0.60 | 0.5000 | 0.5500 | FAIL |
| Factual Correctness (precision) | > 0.60 | 0.3300 | 0.4300 | FAIL |
| Factual Correctness (recall) | > 0.60 | 0.8000 | 0.8000 | PASS |

[Pytest XML](pytest.xml) · [Per-question scores](ragas-results.csv) · [Mentor answers and retrieved contexts](evaluation-dataset.json) · [Previous DIAL run](../report.md)

## Response length

| Question | Previous DIAL words | Revised prompt words |
| --- | ---: | ---: |
| What is the purpose of the Page Object Model in this module? | 169 | 153 |
| What is the purpose of the 'Clear completed' button? | 89 | 87 |
| What is the role of the Page Object Generator class in the diagram? | 178 | 140 |
| How do you set environment variables for LiteLLM when using EPAM DIAL? | 195 | 180 |
| What are some resources for learning about prompt engineering? | 85 | 103 |
