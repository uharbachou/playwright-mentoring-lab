from pathlib import Path
from typing import Optional, List

from gherkin import Parser
from gherkin.parser_types import GherkinDocument
from gherkin.pickles.compiler import GherkinDocumentWithURI, Compiler
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .model import chat_model


@tool
def ask_human(question: str) -> str:
    """
    Ask a question to human user and receive an answer.

    Args:
        question (str): questions string

    Returns:
        str: human user's answer
    """
    return input(f"{question}:\n").strip().lower()


@tool
def read_file(file_path: str) -> str:
    """
    Read the content of a file at the given path.

    Args:
        file_path (str): absolute file path to read contents.

    Returns:
        str: The content of the file.
    """
    try:
        return Path(file_path).read_text()
    except Exception as e:
        return f"Error reading file {file_path}: {e}"


@tool
def write_file(contents: str, file_path: str) -> str:
    """
    Write content to a file at the given path (overwrites existing file).

    Args:
        contents (str): converted test case contents
        file_path (str): absolute file path where to write contents

    Returns:
        str: Confirmation message.
    """
    try:
        Path(file_path).write_text(contents)
        return "File written successfully."
    except Exception as e:
        raise ValueError(f"Failed to write a file {file_path}: {str(e)}")


@tool
def convert_to_gherkin_format(test_case: str) -> str:
    """
    Converts test case to gherkin format.

    Args:
        test_case (str): text of the test case to be converted.

    Returns:
        str: converted test case.
    """
    try:
        llm = chat_model()
        prompt = f"""
        Convert this test case to Gherkin format.

        Test Case:
        ```{test_case}```
        """
        return llm.invoke(input=prompt).text()
    except Exception as e:
        raise ValueError(f"Error converting test case to Gherkin format: {str(e)}")

class TestStep(BaseModel):
    action: str = Field(description="Action to perform.")
    data: Optional[str] = Field(description="Data to use, if required.")
    expected_result: str = Field(description="Expected result of the action.")

class TestCase(BaseModel):
    description: str = Field(description="Test description.")
    prerequisites: List[TestStep] = Field(description="Test prerequisites.")
    steps: List[TestStep] = Field(description="Test steps.")

@tool
def convert_to_classical_format(test_case: str) -> TestCase:
    """
    Converts test case to classical format (action, data, expected result).

    Args:
        test_case (str): text of the test case to be converted.

    Returns:
        str: converted test case.
    """
    try:
        llm = chat_model()
        prompt = f"""
        Convert this test case to classical format
        list of steps which have action, data (optionally) and expected result.

        Test Case:
        ```{test_case}```
        """
        return llm.with_structured_output(schema=TestCase, method="function_calling").invoke(prompt)
    except Exception as e:
        raise ValueError(f"Error converting test case to classical format: {str(e)}")

@tool
def validate_gherkin_format(test_case: str) -> str:
    """
    Validates if the test case follows proper Gherkin syntax using the official Gherkin parser.
    Provides detailed error messages for syntax violations.

    Args:
        test_case (str): test case text to validate in Gherkin format.

    Returns:
        str: Validation result with detailed error messages or success confirmation.
    """
    try:
        gherkin_document: GherkinDocument = Parser().parse(test_case)
        gherkin_document_with_uri = GherkinDocumentWithURI(
            feature=gherkin_document['feature'],
            comments=gherkin_document['comments'],
            uri="uri_of_the_feature.feature"
        )
        Compiler().compile(gherkin_document_with_uri)
        return "Gherkin format validation passed"
    except Exception as e:
        return f"Validation failed: {e}"

@tool
def validate_classical_format(test_case: TestCase) -> str:
    """
    Validates if the test case has description and steps.

    Args:
        test_case (TestCase): test case text to validate

    Returns:
        str: Validation result with error message or success confirmation.
    """
    try:
        assert test_case.description != "", 'Test description is empty'
        assert len(test_case.steps) != 0, 'Test has no test steps'
        return "Classical format validation passed"
    except Exception as e:
        return f"Validation failed: {e}"
