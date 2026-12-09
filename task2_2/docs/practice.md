# Module 2. Part 2: RAG Applications Testing - Practical Task

## Task Title: Build a Test Suite for the SimpleMentorApplication RAG System

### System Under Test
You will be testing the [`SimpleMentorApplication`](data/mentor_app), a RAG-based AI mentor
designed to answer student questions based on the program's learning materials.

See details in [Architecture Guidelines](architecture.md)

### Your Mission
Your goal is to develop a comprehensive test suite using the **Ragas framework**
to quantitatively evaluate the performance of the `SimpleMentorApplication`.

Your tests must validate the system against the non-functional requirements outlined
in the [Architecture Guidelines](architecture.md) document.

### Testing Tools & Setup
*   **Primary Tool:** Ragas
*   **LLM for Evaluation:** LiteLLM (configured via `evaluator_llm` fixture)
*   **Embeddings for Evaluation:** HuggingFaceEmbedding (configured via `evaluator_embeddings` fixture)
*   **Test Framework:** Pytest
*   **Test Data Generation:** Ragas `TestsetGenerator`

You are provided with a [sample test suite](code_samples/test_ragas_sample.py)
demonstrating the core patterns and fixtures. Use it as a starting point.

### Task Requirements

**1. Generate a High-Quality Test Dataset**
*   Use the `TestsetGenerator` from Ragas to create a dataset of at least 5 diverse test samples.
*   The generator must use the actual program documents (from `DocumentsDb`) as its source.
*   Your dataset must be cached to a JSON file to avoid re-generation on subsequent test runs.
*   **Deliverable:** A `dataset` fixture that returns a Ragas `EvaluationDataset`.

**2. Implement Core Metric Tests**
For the generated dataset, write individual test functions that evaluate and assert
the following Ragas metrics. Use a median score across all samples for your assertions.

| Metric | Category | What it Measures | Target Score | Test Function Name |
| :--- | :--- | :--- | :--- | :--- |
| **Faithfulness** | Generation | Factual consistency with context | > 0.6 | `test_faithfulness` |
| **Answer Relevancy** | Generation | Relevance to the original query | > 0.6 | `test_answer_relevancy` |
| **Context Recall** | Retrieval | Retrieval of all relevant info | > 0.6 | `test_context_recall` |
| **Semantic Similarity** | Generation | Meaning match with ground truth | > 0.7 | `test_semantic_similarity` |
| **Answer Accuracy** | Overall | Overall correctness of the answer | > 0.6 | `test_answer_accuracy` |

**3. Execute a Full Evaluation Run**
*   Implement a test that runs a full Ragas evaluation
with all the metrics listed above (and others if you wish).
*   This test does not need to assert but should generate a
complete results dataframe for analysis.
*   **Deliverable:** Pytest test execution report.

### Success Criteria
Your solution will be evaluated based on:

1.  **Correctness:** Tests run without errors and correctly use Ragas metrics and fixtures.
2.  **Completeness:** All five required metric tests are implemented.
3.  **Data Handling:** The test dataset is generated from real documents and properly cached.
4.  **Assertion Quality:** Assertions use median scores and check against the specified target thresholds.
5.  **Code Quality:** Code is clean, well-commented, and follows the patterns established in the sample suite.

### Getting Started

1.  **Familiarize yourself** with the [Architecture Guidelines](architecture.md) document and
the provided code samples.
2.  **Examine the Application Under Test:** Understand how `SimpleMentorApplication`
and `DocumentsRetriever` work.
3.  **Set up your fixtures:** Base your `dataset` fixture on the provided example,
modifying it to use the `TestsetGenerator` with the correct document source.
4.  **Write one test at a time:** Start with `test_faithfulness` to ensure your setup works,
then proceed to the others.

### Interpreting Your Results
A failed test is the starting point for investigation, not the end.
Use this guide to perform root cause analysis on your RAG pipeline:

*   **`Low Faithfulness` but `High Context Recall/Precision`?**
    *   **Diagnosis:** The retriever is working well and finding the correct information,
    but the LLM is **hallucinating** or ignoring the provided context.
    *   **Action:** Investigate the LLM's system prompt. It may need to be strengthened to emphasize
    grounding the answer strictly in the provided context.

*   **`Low Faithfulness` and `Low Context Recall`?**
    *   **Diagnosis:** The retriever is failing to find the relevant information.
    The LLM cannot be faithful to context it never received.
    *   **Action:** Investigate your retrieval step. Tune your chunk size, experiment
    with different embedding models, or adjust your retrieval strategy (e.g., adding metadata filters).

*   **`Low Answer Relevancy`?**
    *   **Diagnosis:** The answer is vague, generic, or doesn't directly address the query.
    *   **Action:** This is often a prompt engineering issue. Refine the system
    prompt to instruct the LLM to be direct and concise.

### Best Practices for Cost & Efficiency
Ragas evaluations use LLMs and can be computationally expensive.
Follow these tips to manage cost and time:
*   **Cache Your Dataset:** The provided pattern of saving the dataset to a JSON file is mandatory.
It prevents re-running expensive LLM calls for test data generation on every test execution.
*   **Start Small:** Begin with a `testset_size` of 2 or 3 to verify your entire
pipeline works correctly before scaling to 5+ samples.
*   **Use Cost-Effective Models:** For the `evaluator_llm` and `TestsetGenerator`,
consider using `*-mini` models instead of more expensive models like `gpt-4`.
The trade-off in evaluation quality is often acceptable for development and testing.


### Final Deliverable
A pytest test module or modules containing all required fixtures and test functions.
