"""Local contracts and parser checks. No network or credentials required."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.agents import AgentAction
from langchain_core.chat_history import InMemoryChatMessageHistory
from pydantic import ValidationError

from data import tools
from data.convert_test_cases_agent import ConvertTestCasesAgent
from python.agent_judge import LangChainOutputParser

DATA = Path(tools.__file__).parent


@pytest.mark.parametrize("filename", ["sample_test.feature", "sample_test.json"])
def test_file_round_trip(tmp_path, filename):
    text = (DATA / filename).read_text()
    path = str(tmp_path / filename)
    tools.write_file.invoke({"file_path": path, "contents": text})
    assert tools.read_file.invoke({"file_path": path}) == text


def test_file_errors(tmp_path):
    missing = str(tmp_path / "missing" / "case.json")
    assert tools.read_file.invoke({"file_path": missing}).startswith("Error reading file")
    with pytest.raises(ValueError, match="Failed to write"):
        tools.write_file.invoke({"file_path": missing, "contents": "{}"})


@pytest.mark.parametrize("invalid", ["", "Scenario: missing feature", "not a feature"])
def test_gherkin_validator(invalid):
    validate = tools.validate_gherkin_format.invoke
    valid = (DATA / "sample_test.feature").read_text()
    assert validate({"test_case": valid}) == "Gherkin format validation passed"
    assert validate({"test_case": invalid}).startswith("Validation failed")


@pytest.mark.parametrize("field, value", [("description", ""), ("steps", [])])
def test_classical_validator(field, value):
    data = json.loads((DATA / "sample_test.json").read_text())
    validate = tools.validate_classical_format.invoke
    assert validate({"test_case": data}) == "Classical format validation passed"
    assert validate({"test_case": {**data, field: value}}).startswith("Validation failed")
    del data["steps"][0]["expected_result"]
    with pytest.raises(ValidationError):
        validate({"test_case": data})


def test_human_answer():
    with patch("builtins.input", return_value=" JSON ") as human:
        assert tools.ask_human.invoke({"question": "Target format?"}) == "json"
    human.assert_called_once_with("Target format?:\n")


def test_history_preserves_prior_turn_and_structured_tool_result():
    memory = InMemoryChatMessageHistory()
    for question, answer in [("First", "Done"), ("Again", "Saved")]:
        memory.add_user_message(question)
        memory.add_ai_message(answer)
    converted = tools.TestCase.model_validate_json((DATA / "sample_test.json").read_text())
    action = AgentAction(
        tool="convert_to_classical_format", tool_input={"test_case": "Example"}, log=""
    )
    response = {"input": "Again", "output": "Saved", "intermediate_steps": [(action, converted)]}
    history = json.loads(LangChainOutputParser.get_readable_history("Rules", memory, response))
    assert history == [
        {"SYSTEM": "Rules"},
        {"HUMAN": "First"},
        {"AI": "Done"},
        {"HUMAN": "Again"},
        {"tool": action.tool, "arguments": action.tool_input, "result": converted.model_dump()},
        {"AI": "Saved"},
    ]


def test_exposed_tool_schemas():
    definitions = json.loads(
        LangChainOutputParser.get_tools_definitions(ConvertTestCasesAgent.tools)
    )
    params = {tool["function"]["name"]: tool["function"]["parameters"] for tool in definitions}
    assert set(params) == {
        "read_file",
        "write_file",
        "ask_human",
        "convert_to_gherkin_format",
        "convert_to_classical_format",
        "validate_gherkin_format",
        "validate_classical_format",
    }
    assert set(params["write_file"]["required"]) == {"file_path", "contents"}
