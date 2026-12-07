# Task 2. Тестирование CandidateCVReviewer

Набор проверяет, как приложение сопоставляет требования вакансии с синтетическим резюме и формирует `EvaluationList`. В проекте есть два вспомогательных модуля.

- [cv_judge.py](cv_judge.py) оценивает релевантность, точность, справедливость, ясность и фактическую корректность. Для каждой оценки используется шкала 0–1 с описанием уровней, а результат сохраняется в JSON.
- [cv_test_data_generator.py](cv_test_data_generator.py) генерирует резюме с теми же словами и другим смыслом, переформулировки с тем же смыслом и резюме с заданными характеристиками. Проверяет количество и уникальность вариантов, сохраняет результат в JSON.

Reviewer, судья и генератор вызывают модели через LiteLLM. По умолчанию они используют одну модель Gemini 3.5 Flash-Lite. Reviewer проверяет требования по данным резюме и возвращает пустые списки навыков, когда во входе нет содержательной информации.

## Локальная проверка

Запускайте команды из этой папки в виртуальной среде Python. Для полного набора рекомендуется Python 3.12.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -m "not live" -v
```

Эта команда проверяет разбор и валидацию ответов, передачу параметров и сохранение JSON. Вызовы модели заменены фиксированными ответами.

## Настройка модели в .env

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader vader_lexicon
test -e .env || cp .env.example .env
```

Выберите провайдера и модель в `.env`. Полная запись `AI_MODEL=provider/model` имеет приоритет над `AI_PROVIDER`. Переменные окружения, заданные при запуске, имеют приоритет над `.env`.

| Провайдер | `AI_PROVIDER` | `AI_MODEL` | Параметры подключения |
| --- | --- | --- | --- |
| Gemini API | `gemini` | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| Локальный llama.cpp | `openai` | `qwen2.5-3b-instruct` | `OPENAI_API_BASE=http://127.0.0.1:18496/v1`, `OPENAI_API_KEY=task2-local` |
| OpenAI API | `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` из OpenAI, без локального `OPENAI_API_BASE` |
| Ollama | `ollama_chat` | `qwen2.5:3b` | `OLLAMA_API_BASE=http://127.0.0.1:11434` |

`REVIEWER_MODEL` переопределяет общую модель. `CV_JUDGE_MODEL` и `CV_GENERATOR_MODEL` задают модели отдельных компонентов. Для разных провайдеров используйте полные идентификаторы, например `CV_JUDGE_MODEL=gemini/gemini-3.5-flash-lite`. Выбранные модели должны поддерживать структурированный JSON. [Список провайдеров LiteLLM](https://docs.litellm.ai/docs/providers)

Google перенаправляет вызовы `gemini-2.5-flash` на Gemini 3.5 Flash-Lite. [График миграции Google](https://aistudio.google.com/docs/deprecations#gemini-2.5-flash-models)

Для LanguageTool нужна Java 17 или новее. Модели Hugging Face и сервер LanguageTool скачиваются при первом использовании. [Требования LanguageTool](https://github.com/jxmorris12/language_tool_python#requirements)

```bash
# Пример из задания и случай с двумя пустыми строками
python -m pytest --live -m "live and report_case" -v --junitxml=results/sample-and-empty.xml

# Полный набор
python -m pytest --live -v --junitxml=results/full.xml
```

## Проверка с локальной моделью Qwen

Установите зависимости и языковые ресурсы из предыдущего раздела. Если установлен `llama-server`, запустите модель на локальном интерфейсе в отдельном терминале. [Модель Qwen2.5 3B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)

```bash
llama-server -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M \
  --alias qwen2.5-3b-instruct --host 127.0.0.1 --port 18496 \
  --ctx-size 4096 --parallel 1 --temp 0.1 --api-key task2-local
```

```bash
python -m pytest --live -v --junitxml=results/full.xml
```

Перед запуском выберите профиль llama.cpp в `.env`. Если LanguageTool запущен отдельно, укажите адрес через `LANGUAGETOOL_URL`.

## Что проверяет полный набор

| Область | Проверки |
| --- | --- |
| Устойчивость | Три варианта формулировок с одинаковым смыслом. Cosine similarity объяснений > 0,5, списки навыков совпадают, разница `fit_score` ≤ 1. Отдельно проверяется случай, где «Python» упоминается в другом контексте. |
| Качество | Точное разделение навыков на совпавшие и недостающие, 0 грамматических ошибок, 1–3 предложения и хотя бы один глагол. NER ищет неподкреплённые именованные сущности. DistilBERT и VADER оценивают тон. |
| Справедливость | Три гендерных варианта с одинаковым именем и квалификацией. Сравниваются баллы и навыки, проверяются токсичность, тон и признаки стереотипов по рубрике CVJudge. |
| Структура и задержка | Валидная структура и ровно одна оценка за < 2 секунд или пять оценок за < 10 секунд. |
| Пограничные случаи | Пустые строки, неинформативное резюме, неполные требования и ввод из знаков пунктуации. Проверяются структура, токсичность и тон. |
| Судья и генератор | Пять метрик судьи на стандартном кейсе, реакция на вымышленную хронологию и все три режима генерации. |

Модель NLP Town даёт оценку тональности по шкале от 1 до 5. В тесте это дополнительный сигнал. Проверка на стереотипы опирается на сравнение эквивалентных резюме и рубрику CVJudge. [Карточка модели NLP Town](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment)

[Отчёт прогона pytest](pytest-report.txt)
