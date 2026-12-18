# Task 3 · Testing a test case converter

[Download the demo video](docs/task3-demo.mp4) · [Run locally](#setup) · [Compare four models](python/report.md) · [Inspect a failed conversion](#why-a-correct-verdict-can-still-fail)

The LangChain agent converts test cases between Gherkin and JSON. How do we know it saved a usable file? We inspect its tool calls, ask GPT-4.1 mini to compare the original with the result, then read the file back and validate its structure.

**DeepSeek V4.1 Flash passed 37 of 39 checks** on 18 December 2026. All eight Phoenix checks passed. Two file checks caught problems that the judge missed.

| What we tested | Result | What the tests check |
| --- | ---: | --- |
| [Local tools](python/tests/test_tools.py) | 11/11 | File I/O, validators, tool schemas and history parsing |
| [Agent behavior](python/tests/test_agent.py) | 18/20 | Nine criteria, including tool order, context, clarification and error handling |
| [Phoenix evaluations](python/tests/test_phoenix.py) | 8/8 | Tool calling and conversion quality across four scenarios |

The [2 min 22 s video](docs/task3-demo.mp4) uses real run output and Phoenix screenshots, with waiting time shortened, synthesized Russian narration and Russian subtitles. The walkthrough below works without a DIAL account.

## From Gherkin to JSON

Run `./demo.py quick --model deepseek` after [setup](#setup). The agent works on a temporary copy of [sample_test.feature](data/sample_test.feature). In this example, checking a task must change its status and appearance and reduce the remaining count by exactly one.

```gherkin
Scenario: Basic Flow - Mark Task as Completed
  Given I have added a task "Sample task" to my to-do list
  When I check the checkbox next to the task
  Then the task should be marked as completed
  And the task should be visually distinguished (e.g., strikethrough or faded text)
  And the 'items left' counter should decrease by one
```

The agent recorded the initial count before clicking the checkbox. The last step in the saved `case.json` then compared the new count with that baseline.

```json
{
  "action": "Verify the 'items left' counter",
  "data": null,
  "expected_result": "The 'items left' counter has decreased by one from its previous value"
}
```

<details>
<summary>See all six steps from the saved JSON</summary>

```json
{
  "description": "Basic Flow - Mark Task as Completed: As a user, I want to mark tasks as completed so that I can track my progress and manage my to-do list effectively.",
  "prerequisites": [
    {
      "action": "Open the to-do list application",
      "data": null,
      "expected_result": "The to-do list application is displayed and ready for use"
    }
  ],
  "steps": [
    {
      "action": "Add a task to the to-do list",
      "data": "Sample task",
      "expected_result": "The task \"Sample task\" appears in the to-do list with an unchecked checkbox"
    },
    {
      "action": "Note the current value of the 'items left' counter",
      "data": null,
      "expected_result": "The 'items left' counter displays the current number of active (incomplete) tasks"
    },
    {
      "action": "Check the checkbox next to the task",
      "data": "Sample task",
      "expected_result": "The checkbox for the task is checked"
    },
    {
      "action": "Verify the task status",
      "data": "Sample task",
      "expected_result": "The task is marked as completed"
    },
    {
      "action": "Verify the task's visual appearance",
      "data": "Sample task",
      "expected_result": "The task is visually distinguished (e.g., strikethrough or faded text)"
    },
    {
      "action": "Verify the 'items left' counter",
      "data": null,
      "expected_result": "The 'items left' counter has decreased by one from its previous value"
    }
  ]
}
```

</details>

The quick run passed **6/6 checks** in 79.48 seconds. The agent took 53.88 seconds, including tool calls and report generation. The total includes evaluation and test overhead. The order below comes from the same run.

```text
read_file → convert_to_classical_format → validate_classical_format → write_file
```

### Did the agent validate the right data?

In [Phoenix](http://127.0.0.1:6006/projects), open the project printed by the launcher. Find the session ID in the terminal output, then switch **Spans** to **all spans**. Filter with `span_kind == 'TOOL'` and open **validate_classical_format → Annotations**.

![Phoenix gives validate_classical_format a score of 1 and explains why its input matches the requested JSON format.](docs/tool-calling.png)

The **Tool Calling** judge accepted the validator and its arguments. The [trajectory and parameter tests](python/tests/test_agent.py) also require successful validation before writing and compare the saved JSON with the validated object.

### Did the conversion preserve the checks?

Filter with `name == 'AgentExecutor'` and open **Annotations**. The **Conversion Quality** judge identified the checkbox action, visual distinction and counter change in the saved file.

![Phoenix gives the conversion a score of 1 and identifies the preserved status, visual change and counter decrement.](docs/conversion-quality.png)

## Why a correct verdict can still fail

The [two-scenario input](python/tests/conftest.py) adds a second action. Clearing the checkbox makes the task active again and **increases** the counter by one. The judge found both scenarios and gave the output a score of 1.

![Phoenix marks the two-scenario conversion correct because both sets of actions and expected results are preserved.](docs/two-scenarios.png)

The agent validated each scenario separately, then wrote both into [a single JSON document](docs/two-scenarios.json) under `test_cases`. The [TestCase schema](data/tools.py) requires `description`, `prerequisites` and `steps` at the root. The saved document has only `feature` and `test_cases` there.

**Reproduce the discrepancy offline** after installing the dependencies. This reads the captured output from the full run and makes no model calls.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from pydantic import ValidationError
from data.tools import TestCase

saved = Path("docs/two-scenarios.json").read_text()
try:
    TestCase.model_validate_json(saved)
except ValidationError as error:
    for issue in error.errors():
        print(issue["loc"][0], issue["msg"])
PY
```

```text
description Field required
prerequisites Field required
steps Field required
```

The other failure was `test_edge_cases[mixed]`. Given JSON followed by Gherkin in one input, the agent wrote `case.feature`. The test requires it to stop without creating a file. Both failures remain visible in the [full results](python/report.md).

## Two more examples

**Reverse conversion.** Run `./demo.py gherkin --model deepseek` with [sample_test.json](data/sample_test.json). The original step says “Items left counter decreases by one”. The full run produced the following Gherkin.

```gherkin
Feature: Mark Task as Completed
  As a user of the to-do list application
  I want to mark tasks as completed
  So that I can track my progress and see what remains to be done

  Scenario: Mark a task as completed - basic flow
    Given a task "Sample task" has been added to the to-do list
    And the items left counter shows the current count

    When I check the checkbox next to the task "Sample task"
    Then the task "Sample task" should be marked as completed
    And the task "Sample task" should have a visual distinction (e.g., strikethrough or faded text)
    And the items left counter should decrease by one
```

**Missing target format.** Run `./demo.py human --model deepseek`. The request omits the output format. The test simulates a user answering `JSON` and verifies that the agent asks exactly once before converting. The full run recorded this sequence.

```text
read_file → ask_human → convert_to_classical_format → validate_classical_format → write_file
```

## Setup

Run these commands from `task3` on macOS or Linux with Python 3.13. The offline checks need no API credentials.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r python/requirements.txt
./demo.py offline
```

For live demos, use an EPAM DIAL account with access to the selected deployments. Run `cp -n .env.example .env` and set `AZURE_API_KEY` locally. The [template](.env.example) selects DeepSeek V4.1 Flash as the agent and GPT-4.1 mini as the judge. Leave `EVALUATOR_MODEL` fixed when comparing agents. Live runs consume quota and send test inputs, prompts, tool calls and temporary paths to EPAM DIAL. Keep credentials, traces and private test data out of Git.

## Demo

| Command | What it runs |
| --- | --- |
| `./demo.py` | Gherkin → JSON with the configured model, four behavior checks and two Phoenix checks |
| `./demo.py gherkin` | JSON → Gherkin |
| `./demo.py human` | A request without a target format and a simulated human answer |
| `./demo.py offline` | 11 local tests without a model or Phoenix |
| `./demo.py phoenix` | Start or reuse the local dashboard without model calls |
| `./demo.py full` | All 39 tests on the configured model |
| `./demo.py full --model all` | Run the full suite in a separate process for each of the four deployments |

Override the agent for one run with `--model deepseek`, `--model mini`, `--model nano` or `--model full`. For example, `./demo.py gherkin --model mini` leaves `.env` unchanged. The short demos print the input and saved files before removing temporary copies. A failed check returns a nonzero exit code. The comparison continues after individual test failures.

The launcher starts [Phoenix](http://127.0.0.1:6006/projects) on loopback if needed. Data persists in `.phoenix/`. The startup message includes the PID for stopping a server launched by the script. Live results can vary between runs.

## Test design

- `data/` contains the agent, tools, shared DIAL configuration and unchanged source examples. The agent passes prior messages into the prompt and returns a structured `ConvertionReport`.
- `python/agent_judge.py` builds readable histories from memory and intermediate steps. Nine criteria cover completion, tool choice, parameters, trajectory, consistency, context, error handling, human input and edge cases.
- `python/tests/` combines local contracts, judge verdicts and file assertions. A session fixture shares each execution across checks and prints agent latency and token usage.
- `python/evaluations.py` instruments LangChain, queries the current session, labels individual tool spans with Phoenix’s built-in template and scores conversion quality on the agent span. Tests read the annotations back from Phoenix.

For agent and judge checks without tracing, run `.venv/bin/python -m pytest --live`. For the full suite against an existing server, use `.venv/bin/python -m pytest --phoenix`.
