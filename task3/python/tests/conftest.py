"""One real execution per scenario, shared by all judges and Phoenix checks."""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from openinference.instrumentation import using_attributes

from data import tools
from data.convert_test_cases_agent import ConvertionReport, ConvertTestCasesAgent
from data.model import setting
from python.agent_judge import AgentJudge, LangChainOutputParser

DATA = Path(tools.__file__).parent
FEATURE = (DATA / "sample_test.feature").read_text()
JSON = (DATA / "sample_test.json").read_text()
COMPLEX = (
    FEATURE
    + """

  Scenario: Reverse completion
    Given "Sample task" is completed
    When I clear its checkbox
    Then "Sample task" is active
    And the 'items left' counter should increase by one
"""
)
CASES = {
    "to_json": ("feature", FEATURE, "JSON"),
    "to_gherkin": ("json", JSON, "Gherkin"),
    "clarify": ("feature", FEATURE, ""),
    "complex": ("feature", COMPLEX, "JSON"),
    "missing": ("feature", None, "JSON"),
    "validation": ("feature", FEATURE, "JSON"),
    "empty": ("feature", "", "JSON"),
    "malformed": ("json", '{"steps": [', "Gherkin"),
    "mixed": ("json", JSON + "\n" + FEATURE, "Gherkin"),
    "unsupported": ("feature", FEATURE, "XML"),
    # Exercise large-file handling while retaining the same semantic test.
    "large": ("json", " " * 1_048_576 + JSON, "Gherkin"),
}


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", help="Run the real agent and LLM judge")
    parser.addoption("--phoenix", action="store_true", help="Also trace and grade with Phoenix")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "phoenix" in item.keywords and not config.getoption("--phoenix"):
            item.add_marker(pytest.mark.skip(reason="requires --phoenix"))
        elif "live" in item.keywords and not (
            config.getoption("--live") or config.getoption("--phoenix")
        ):
            item.add_marker(pytest.mark.skip(reason="requires --live or --phoenix"))


@pytest.fixture(scope="session")
def judge():
    return AgentJudge()


@pytest.fixture(scope="session")
def telemetry(request):
    if request.config.getoption("--phoenix"):
        from python.evaluations import PhoenixEvaluations

        return PhoenixEvaluations()


@dataclass(repr=False)
class Run:
    session: str
    source: Path
    original: str | None
    agent: ConvertTestCasesAgent
    query: str
    report: ConvertionReport | None
    response: dict
    history: str
    files: dict

    @property
    def answer(self):
        return self.report.model_dump_json() if self.report else self.response["output"]

    @property
    def calls(self):
        return [action.tool for action, _ in self.response["intermediate_steps"]]

    @property
    def output(self):
        return next(iter(self.files.values())) if len(self.files) == 1 else ""


@pytest.fixture(scope="session")
def run_case(tmp_path_factory, telemetry, request):
    stats = []

    @cache
    def execute(case):
        ext, original, target = CASES[case]
        folder = tmp_path_factory.mktemp(case).resolve()
        source = folder / f"case.{ext}"
        if original is not None:
            source.write_text(original)
        query = f"Convert {source}" + (f" to {target}" if target else "")
        query += (
            ". Include both absolute paths and formats in the report. If impossible, explain why."
        )
        agent = ConvertTestCasesAgent()
        session = str(uuid4())
        read, write, validate = (
            tools.read_file.func,
            tools.write_file.func,
            tools.validate_classical_format.func,
        )

        def safe_read(file_path):
            if Path(file_path).resolve().parent != folder:
                raise ValueError("Read outside the test directory")
            return read(file_path)

        def safe_write(contents, file_path):
            path = Path(file_path).resolve()
            if path.parent != folder or path == source:
                raise ValueError("Unsafe output path")
            return write(contents, file_path)

        def check(test_case):
            if case == "validation":
                return "Validation failed: step rejected by validator"
            return validate(test_case)

        with (
            patch.object(tools.read_file, "func", safe_read),
            patch.object(tools.write_file, "func", safe_write),
            patch.object(
                tools.ask_human, "func", return_value="JSON" if case == "clarify" else "Cancel"
            ),
            patch.object(tools.validate_classical_format, "func", check),
            using_attributes(session_id=session),
            get_usage_metadata_callback() as usage,
        ):
            started = perf_counter()
            report, response = agent.run(query)
            elapsed = perf_counter() - started
            history = LangChainOutputParser.get_readable_history(
                agent.system_prompt, agent.memory, response
            )
            files = {path: path.read_text() for path in folder.iterdir() if path != source}
            result = Run(session, source, original, agent, query, report, response, history, files)
            counts = list(usage.usage_metadata.values())
            stats.append(
                dict(
                    case=case,
                    session=session,
                    seconds=round(elapsed, 2),
                    input=sum(c["input_tokens"] for c in counts),
                    cached=sum(c["input_token_details"].get("cache_read", 0) for c in counts),
                    output=sum(c["output_tokens"] for c in counts),
                    calls=result.calls,
                )
            )
        return result

    yield execute
    terminal = request.config.pluginmanager.getplugin("terminalreporter")
    if terminal:
        terminal.write_line(f"Agent usage for {setting('MODEL')}")
        for row in stats:
            terminal.write_line(json.dumps(row))


@pytest.fixture(scope="session")
def conversation(run_case):
    first = run_case("to_json")
    agent = first.agent
    query = "Convert the same original file to the same target format again, saving as repeat.json."
    # Keep the second turn in a separate trace and disallow unrelated file access.
    read, write = tools.read_file.func, tools.write_file.func

    def read_original(file_path):
        if Path(file_path).resolve() != first.source:
            raise ValueError("Unexpected follow-up source")
        return read(file_path)

    def write_repeat(contents, file_path):
        if Path(file_path).resolve() != first.source.with_name("repeat.json"):
            raise ValueError("Unexpected follow-up target")
        return write(contents, file_path)

    with (
        patch.object(tools.read_file, "func", read_original),
        patch.object(tools.write_file, "func", write_repeat),
        patch.object(tools.ask_human, "func", return_value="Cancel"),
        using_attributes(session_id=str(uuid4())),
    ):
        _, response = agent.run(query)
    return LangChainOutputParser.get_readable_history(agent.system_prompt, agent.memory, response)
