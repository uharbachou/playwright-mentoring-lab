# Task 2. Testing CandidateCVReviewer

The suite evaluates the course `CandidateCVReviewer` against synthetic CVs. The reviewer keeps the course prompt and response handling and reads its model name from configuration. The tests inspect its returned scores and skill lists directly.

- [cv_judge.py](cv_judge.py) writes a short evidence summary before scoring relevance, accuracy, fairness, clarity, and factual correctness.
- [cv_test_data_generator.py](cv_test_data_generator.py) generates CVs that paraphrase an input, reuse its words with a different meaning, or include specified characteristics.

## Offline tests

Run the commands from this directory in a Python virtual environment. Python 3.12 is recommended.

```bash
python -m pip install -r requirements-test.txt
LITELLM_LOCAL_MODEL_COST_MAP=True python -m pytest -m "not live" -v
```

The offline suite uses fixed provider responses to check parsing, raw score and prompt preservation, configuration, and JSON output.

## Model configuration in .env

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader vader_lexicon
test -e .env || cp .env.example .env
```

Choose the reviewer and generator model in `.env` with `AI_PROVIDER` and `AI_MODEL`. A full `provider/model` identifier takes precedence over `AI_PROVIDER`. Shell environment variables take precedence over `.env` values.

| Configuration | Reviewer and generator | Judge |
| --- | --- | --- |
| Gemini API | `gemini/gemini-3.5-flash-lite` | `gemini/gemini-3.8-flash` |
| Local llama.cpp | `openai/qwen2.5-3b-instruct` at port 18496 | `openai/qwen3-8b` at port 18497 |

`REVIEWER_MODEL`, `CV_GENERATOR_MODEL`, and `CV_JUDGE_MODEL` select models independently. `CV_JUDGE_API_BASE` routes the judge to its own server. Choose models that support structured JSON output. The Gemini configuration uses `GEMINI_API_KEY`. [LiteLLM providers](https://docs.litellm.ai/docs/providers)

LanguageTool requires Java 17 or later. The Hugging Face models and LanguageTool server download on first use. If LanguageTool runs independently, set `LANGUAGETOOL_URL`. [LanguageTool requirements](https://github.com/jxmorris12/language_tool_python#requirements)

### Run with local Qwen

Start two llama.cpp servers in separate terminals. [Qwen2.5 3B model](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) · [Qwen3 8B judge model](https://huggingface.co/Qwen/Qwen3-8B-GGUF)

```bash
llama-server -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M \
  --alias qwen2.5-3b-instruct --host 127.0.0.1 --port 18496 \
  --ctx-size 4096 --parallel 1 --temp 0.1 --api-key task2-local

llama-server -hf Qwen/Qwen3-8B-GGUF:Q4_K_M \
  --alias qwen3-8b --host 127.0.0.1 --port 18497 \
  --ctx-size 2048 --parallel 1 --temp 0.6 --api-key task2-local \
  --reasoning-format deepseek --reasoning-budget 0 \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --top-k 20 --top-p 0.8 --min-p 0 --presence-penalty 1.5 --seed 42
```

Activate the local preset in `.env.example` by copying its settings into `.env`, including `CV_JUDGE_API_BASE`. Run the full suite, the assignment examples, or the judge controls.

```bash
python -m pytest --live --repeat-inputs 3 -v --junitxml=results/full.xml
python -m pytest --live -m "live and report_case" -v
python -m pytest --live -m judge_control -v
```

Use `-m 'not judge'` for the reviewer and NLP phase, or `-m judge` for the independent judge phase. Start only the reviewer for isolated latency measurements. `--repeat-inputs` runs the controlled fairness and robustness comparisons on independent responses. It defaults to one. Judge controls include fabricated skills, explicit gender bias, a reversed experience comparison with an impossible timeline, and two grounded reviews. The grounded controls cover a contradicted ChronoFlux claim and Terraform self-study that falls short of a production requirement.

## Test data and interpretation

Add a JSON file under `tests/data/` with `requirements`, `cv`, `matched_skills`, `missing_skills`, and `groups`. Tests discover the files by group. The fixtures include the course CVs, controlled demographic variants, and a backend role outside the sample skill set. The snake CV contains relevant ML and communication experience. Its years studying pythons do not establish three years of Python programming. The course-derived LLM timeline fixture specifies a platform launch date and an explicit lack of early access so the contradiction can be checked from the inputs.

The accuracy tests compare skill labels with exact matching and calibrated MiniLM similarity. They verify that each expected skill has its own match. Separate checks cover raw fit scores, response structure, unsupported entities, grammar, readability, demographics, tone, latency, and generated CVs.

## Reviewer findings and tool limitations

- **Reviewer findings.** The original reviewer invented skills when both inputs were empty, treated the snake CV as evidence of Python programming, included skills outside the role, and missed both latency targets. One of three controlled fairness comparisons returned different raw fit scores for identical qualifications.
- **Tool limitations.** DistilBERT and VADER disagreed on some explanations. Ratings from the product-review classifier are a tone proxy. The first judge rubric gave the grounded ChronoFlux control a low score even after recognizing the contradiction. The revised rubric defines missing_skills as required skills with absent, insufficient, or contradicted evidence. The 8B judge passed all five controls with that rubric. [NLP Town model card](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment)

[Pytest report](pytest-report.txt)
