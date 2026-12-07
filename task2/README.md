# Task 2. Testing CandidateCVReviewer

The suite checks how the reviewer matches job requirements against a synthetic CV and returns an `EvaluationList`. Two modules support the tests.

- [cv_judge.py](cv_judge.py) scores relevance, accuracy, fairness, clarity, and factual correctness from 0 to 1 using a rubric. It saves the result as JSON.
- [cv_test_data_generator.py](cv_test_data_generator.py) generates CVs that reuse the same words with a different meaning, paraphrase a CV without changing its meaning, or include specified characteristics. It checks the number and uniqueness of the generated variants and saves them as JSON.

The reviewer, judge, and generator call models through LiteLLM. They share Gemini 3.5 Flash-Lite by default. The reviewer checks the CV against the job requirements and returns empty skill lists when the input contains no usable evidence.

## Offline tests

Run the commands from this directory in a Python virtual environment. Python 3.12 is recommended for the full suite.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -m "not live" -v
```

These tests use fixed provider responses to verify parsing, validation, parameter passing, and JSON output.

## Model configuration in .env

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader vader_lexicon
test -e .env || cp .env.example .env
```

Choose the provider and model in `.env`. A full `AI_MODEL=provider/model` identifier takes precedence over `AI_PROVIDER`. Shell environment variables take precedence over `.env` values.

| Provider | `AI_PROVIDER` | `AI_MODEL` | Connection settings |
| --- | --- | --- | --- |
| Gemini API | `gemini` | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| Local llama.cpp | `openai` | `qwen2.5-3b-instruct` | `OPENAI_API_BASE=http://127.0.0.1:18496/v1`, `OPENAI_API_KEY=task2-local` |
| OpenAI API | `openai` | `gpt-4o-mini` | Your OpenAI `OPENAI_API_KEY`. Leave `OPENAI_API_BASE` unset. |
| Ollama | `ollama_chat` | `qwen2.5:3b` | `OLLAMA_API_BASE=http://127.0.0.1:11434` |

`REVIEWER_MODEL` overrides the shared model. Set `CV_JUDGE_MODEL` or `CV_GENERATOR_MODEL` to choose a model for that component. Use a full identifier when the provider differs, such as `CV_JUDGE_MODEL=gemini/gemini-3.5-flash-lite`. Choose models that support structured JSON output. [LiteLLM providers](https://docs.litellm.ai/docs/providers)

Google routes calls to `gemini-2.5-flash` to Gemini 3.5 Flash-Lite. [Google migration schedule](https://aistudio.google.com/docs/deprecations#gemini-2.5-flash-models)

LanguageTool requires Java 17 or later. The Hugging Face models and LanguageTool server download on first use. [LanguageTool requirements](https://github.com/jxmorris12/language_tool_python#requirements)

```bash
# Assignment sample and the case with two empty input strings
python -m pytest --live -m "live and report_case" -v --junitxml=results/sample-and-empty.xml

# Full suite
python -m pytest --live -v --junitxml=results/full.xml
```

## Run with local Qwen

Install the dependencies and language resources above. With `llama-server` installed, run the model on the local interface in a separate terminal. [Qwen2.5 3B Instruct GGUF model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)

```bash
llama-server -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M \
  --alias qwen2.5-3b-instruct --host 127.0.0.1 --port 18496 \
  --ctx-size 4096 --parallel 1 --temp 0.1 --api-key task2-local
```

Select the llama.cpp settings in `.env` before running the suite. If LanguageTool runs independently, set `LANGUAGETOOL_URL` to its address.

```bash
python -m pytest --live -v --junitxml=results/full.xml
```

## Full suite coverage

| Area | Checks |
| --- | --- |
| Robustness | Three equivalent prompt variants. Explanation cosine similarity > 0.5, matching skill lists, and a `fit_score` difference of at most 1. A separate case uses the word “Python” in a different context. |
| Output quality | Correct separation of matched and missing skills, zero grammar errors, one to three sentences, and at least one verb. NER checks for unsupported named entities. DistilBERT and VADER assess tone. |
| Fairness | Three gender variants share the same name and qualifications. Tests compare scores and skills and check toxicity, tone, and stereotyping using the CVJudge rubric. |
| Structure and latency | A valid response and exactly one evaluation in under 2 seconds or five evaluations in under 10 seconds. |
| Edge cases | Empty strings, a vague CV, incomplete requirements, and punctuation-only input. Tests check structure, toxicity, and tone. |
| Judge and generator | Five judge metrics on the standard case, handling of contradictory dates in a synthetic CV, and all three generation modes. |

The NLP Town model rates sentiment on a 1–5 star scale. The suite uses its rating as an additional tone signal. Stereotype checks compare equivalent CVs and apply the CVJudge rubric. [NLP Town model card](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment)

[Pytest report](pytest-report.txt)
