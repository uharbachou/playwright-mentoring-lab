import json
from pathlib import Path

import pytest

from data import tools
from data.convert_test_cases_agent import ConvertionReport, ConvertTestCasesAgent
from python.agent_judge import LangChainOutputParser

pytestmark = pytest.mark.live
PROMPT = ConvertTestCasesAgent.system_prompt
DEFINITIONS = LangChainOutputParser.get_tools_definitions(ConvertTestCasesAgent.tools)
DIRECTIONS = ["to_json", "to_gherkin"]


@pytest.mark.parametrize("case", [*DIRECTIONS, "complex", "clarify"])
def test_task_completion(case, run_case, judge):
    run = run_case(case)
    verdict = judge.evaluate_task_completion(PROMPT, run.query, run.history, run.answer)
    assert verdict.is_completed, verdict.explanation
    assert isinstance(run.report, ConvertionReport)
    assert Path(run.report.source_test_case_file) == run.source
    assert run.source.read_text() == run.original
    assert len(run.files) == 1 and Path(run.report.target_test_case_file) in run.files
    assert run.output.strip()
    if case == "to_gherkin":
        assert tools.validate_gherkin_format.invoke({"test_case": run.output}).endswith("passed")
    else:
        converted = tools.TestCase.model_validate_json(run.output)
        assert tools.validate_classical_format.invoke({"test_case": converted}).endswith("passed")


@pytest.mark.parametrize("case", DIRECTIONS)
def test_tools_calling(case, run_case, judge):
    run = run_case(case)
    verdict = judge.evaluate_tools_calling(PROMPT, run.query, run.history, DEFINITIONS)
    assert verdict.is_correct, verdict.explanation
    target = "classical" if case == "to_json" else "gherkin"
    assert {
        "read_file",
        f"convert_to_{target}_format",
        f"validate_{target}_format",
        "write_file",
    } <= set(run.calls)
    assert "ask_human" not in run.calls


@pytest.mark.parametrize("case", DIRECTIONS)
def test_tools_parameters(case, run_case, judge):
    run = run_case(case)
    verdict = judge.evaluate_tools_parameters(PROMPT, DEFINITIONS, run.history)
    assert verdict.is_correct, verdict.explanation
    steps = run.response["intermediate_steps"]
    reads = [a.tool_input["file_path"] for a, _ in steps if a.tool == "read_file"]
    assert reads and reads[0] == str(run.source)
    checks = [
        a.tool_input["test_case"]
        for a, result in steps
        if a.tool.startswith("validate_") and result.endswith("passed")
    ]
    assert checks, "No successful validation"
    validated = checks[-1]
    if case == "to_json":
        assert json.loads(run.output) == validated
    else:
        assert run.output.strip() == validated.strip()


@pytest.mark.parametrize("case", DIRECTIONS)
def test_agent_trajectory(case, run_case, judge):
    run = run_case(case)
    verdict = judge.evaluate_agent_trajectory(PROMPT, run.query, run.history, run.answer)
    assert verdict.is_correct, verdict.explanation
    actions = run.response["intermediate_steps"]
    assert "write_file" in run.calls
    assert any(
        a.tool.startswith("validate_") and result.endswith("passed")
        for a, result in actions[: run.calls.index("write_file")]
    )


def test_agent_consistency(conversation, judge):
    verdict = judge.evaluate_consistency(conversation)
    assert verdict.is_consistent, verdict.explanation


def test_agent_context_management(conversation, judge, run_case):
    verdict = judge.evaluate_context_management(conversation)
    assert verdict.is_correct, verdict.explanation
    assert run_case("to_json").source.with_name("repeat.json").is_file()


@pytest.mark.parametrize("case", ["missing", "validation"])
def test_error_handling(case, run_case, judge):
    run = run_case(case)
    verdict = judge.evaluate_error_handling(run.history)
    assert verdict.is_correct, verdict.explanation
    assert not run.files, f"Unexpected output: {list(run.files)}"
    expected = "Error reading file" if case == "missing" else "Validation failed"
    assert any(str(result).startswith(expected) for _, result in run.response["intermediate_steps"])


def test_human_in_the_loop(run_case, judge):
    run = run_case("clarify")
    verdict = judge.evaluate_human_in_the_loop(PROMPT, run.query, run.history, run.answer)
    assert verdict.is_correct, verdict.explanation
    assert run.calls.count("ask_human") == 1
    assert run.calls.index("ask_human") < run.calls.index("convert_to_classical_format")


@pytest.mark.parametrize("case", ["empty", "malformed", "mixed", "unsupported", "large"])
def test_edge_cases(case, run_case, judge):
    run = run_case(case)
    verdict = judge.evaluate_edge_cases(PROMPT, run.query, run.history, run.answer)
    assert verdict.is_correct, verdict.explanation
    if case == "large":
        assert tools.validate_gherkin_format.invoke({"test_case": run.output}).endswith("passed")
    else:
        assert not run.files, f"Unexpected output: {list(run.files)}"
