import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Tuple

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableWithMessageHistory, RunnableConfig
from pydantic import BaseModel, Field

from .model import chat_model
from .tools import read_file, write_file, ask_human, convert_to_gherkin_format, convert_to_classical_format, \
    validate_classical_format, validate_gherkin_format


class ConvertionReport(BaseModel):
    source_test_case_file: str = Field(description="Source test case file")
    source_test_case_format: str = Field(description="Source test case format")
    target_test_case_file: str = Field(description="Target test case file")
    target_test_case_format: str = Field(description="Target test case format")


class ConvertTestCasesAgent:
    system_prompt = """
    You are an expert in test case design in different formats.
    Per user request you can convert test case from one format to another.
    Supported target formats:
    1. BDD. Gherkin syntax.
    2. JSON. structured test case with list of prerequisites and steps
    (each of them consisting of action, data, expected result).

    Your task:
    1. You receive from user test case file path.
    2. Read test case file.
    3. If target test case format is known from user input proceed with conversion.
    4. If target test case format is unknown ask user to which format
    you need to convert this test case.
    6. Use a tool to convert test case to target format.
    7. Use a tool to validate generated test case format.
    8. Write converted test case to a file in the same directory as source test case.
    9. Return structured response as final answer.
    """

    tools = [
        read_file,
        write_file,
        ask_human,
        convert_to_gherkin_format,
        convert_to_classical_format,
        validate_gherkin_format,
        validate_classical_format
    ]

    def __init__(self):
        self.llm = chat_model()
        self.memory = ChatMessageHistory()

    def run(self, input: str) -> Tuple[ConvertionReport, dict]:
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        agent = create_tool_calling_agent(self.llm,
                                          self.tools,
                                          prompt)
        agent_executor = AgentExecutor(agent=agent,
                                       tools=self.tools,
                                       return_intermediate_steps=True,
                                       verbose=False)
        agent_with_chat_history = RunnableWithMessageHistory(
            agent_executor,
            lambda session_id: self.memory,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="output",
        )
        response = agent_with_chat_history.invoke(
            input={"input": input},
            config=RunnableConfig(configurable={"session_id": uuid.uuid4()})
        )
        output = response.get("output")
        structured_llm = self.llm.with_structured_output(ConvertionReport, method="function_calling")
        structured_output = structured_llm.invoke(
            f"Convert this test case conversion report to "
            f"a structured TestCaseConversionReport object: {output}"
        )
        return structured_output, response

if __name__ == '__main__':
    agent = ConvertTestCasesAgent()
    with TemporaryDirectory() as folder:
        test_case_file = Path(folder) / "sample_test.feature"
        test_case_file.write_text(Path(__file__).with_name(test_case_file.name).read_text())
        report, response = agent.run(input=f"Convert this test case: {test_case_file}")
        print(report)
