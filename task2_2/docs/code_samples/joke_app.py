import os

from llama_index.core.output_parsers import PydanticOutputParser
from llama_index.core import PromptTemplate
from llama_index.llms.litellm import LiteLLM

from typing import List, Optional

from pydantic import BaseModel, Field

from joke_retriever import JokeRetriever

class Joke(BaseModel):
    joke_text: str = Field(description="Text of the joke")

class JokeSummary(BaseModel):
    summary_text: str = Field(description="Text of the joke summary")

class JokeList(BaseModel):
    jokes: List[Joke] = Field(description='Joke list')

class JokeReport(BaseModel):
    is_new_joke: bool = Field(
        description="Is this new joke or old joke?")
    most_similar_joke: Joke = Field(
        description="Most similar joke")

class JokeApp:

    @staticmethod
    def generate_jokes(query: str, number: int) -> JokeList:

        prompt_template = PromptTemplate(
            template="topic: {query}, number: {number}",
            template_format="f-string",
            input_variables="query,number"
        )
        llm = LiteLLM(
            model=os.environ["MODEL"],
            system_prompt="You are an expert in telling jokes."
                          "Generate a number of jokes on a topic provided by user."
                          "Joke should be long enough: 5-10 lines.")

        return llm.structured_predict(
            prompt=prompt_template,
            output_parser=PydanticOutputParser(JokeList),
            output_cls=JokeList,
            query=query,
            number=number
        )

    @staticmethod
    def rephrase_jokes(joke_list: JokeList) -> JokeList:

        prompt_template = PromptTemplate(
            template="jokes list: {joke_list}",
            template_format="f-string",
            input_variables="joke_list"
        )
        llm = LiteLLM(
            model=os.environ["MODEL"],
            system_prompt="You are an expert in rephrasing jokes."
                          "You receive a number of jokes. "
                          "You task is the rephrase them so that the meaning will be the same."
                          "The order of rephrased jokes should be the same as original jokes list.")

        return llm.structured_predict(
            prompt=prompt_template,
            output_parser=PydanticOutputParser(JokeList),
            output_cls=JokeList,
            joke_list=joke_list.model_dump_json()
        )

    @staticmethod
    def is_this_an_old_joke(joke: str, context: Optional[str] = None) -> JokeReport:
        llm = LiteLLM(
            model=os.environ["MODEL"],
            system_prompt="You are an expert in jokes. "
                          "You receive a joke from user. "
                          "Your task is to define is this a new joke or and old one."
                          "Base your response on provided context - "
                          "most similar jokes to this one. "
                          "Provide arguments for your decision.")
        if not context:
            context = JokeRetriever().retrieve_context(query=joke)
            print(context)

        prompt_template = PromptTemplate(
            template="joke: {joke}, context: {context}",
            template_format="f-string",
            input_variables="joke,context"
        )

        return llm.structured_predict(
            prompt=prompt_template,
            output_parser=PydanticOutputParser(JokeReport),
            output_cls=JokeReport,
            joke=joke,
            context=context
        )

    @staticmethod
    def summarize(joke_text: str) -> JokeSummary:
        llm = LiteLLM(
            model=os.environ["MODEL"],
            system_prompt="You are an expert creating good summaries from long jokes.")

        prompt_template = PromptTemplate(
            template="joke: {joke}",
            template_format="f-string",
            input_variables="joke"
        )

        return llm.structured_predict(
            prompt=prompt_template,
            output_parser=PydanticOutputParser(JokeSummary),
            output_cls=JokeSummary,
            joke=joke_text
        )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    # For EPAM DIAL uyou need the following environment variables in '.env' file:
    # AZURE_API_VERSION=2024-10-21
    # AZURE_API_BASE=https://ai-proxy.lab.epam.com
    # AZURE_API_KEY=your_apikey

    joke_app = JokeApp()
    jokes = joke_app.generate_jokes(
        query="Deepseek, Grok and ChatGPT walking to a bar",
        number=1
    )
    print(jokes.model_dump_json(indent=2))

    summary = joke_app.summarize(jokes.jokes[0].joke_text)
    print(summary)

    joke_report = joke_app.is_this_an_old_joke(jokes.jokes[0].joke_text)
    print(joke_report.model_dump_json(indent=2))
