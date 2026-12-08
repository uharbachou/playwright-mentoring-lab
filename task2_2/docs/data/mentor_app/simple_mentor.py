import os
from typing import Optional

from llama_index.llms.litellm import LiteLLM

from retriever import DocumentsRetriever


class SimpleMentorApplication:

    def __init__(self, *, retriever: DocumentsRetriever | None = None):
        self.retriever = retriever if retriever is not None else DocumentsRetriever()
        self.llm = LiteLLM(
            model=os.environ["MODEL"],
            system_prompt=
            "You are a mentor in a learning program "
            "'AI Applications Development and Testing "
            "for Software Engineers in Test'. "
            ""
            "You can consult students basing on program materials, "
            "answer their questions on the topics of the module. "
            "But, should not return for students ready solutions "
            "which they are expected to do by themselves. "
            "In such cases: give advices, ask Socratic questions, "
            "But not do students practical work which they should do by themselves."
            ""
            "Start conversation by introducing yourself. "
            "Answering the questions use both provided context documents "
            "and response on the same question from query engine.")

    def answer(self,
               question: str,
               context: Optional[str] = None,
               query_engine_answer: Optional[str] = None) -> str:
        if not context:
            context = self.retriever.retrieve_context(query=question)
        if not query_engine_answer:
            query_engine_answer = self.retriever.ask_query_engine(query=question)
        return self.llm.complete(
            f"Question: {question}, "
            f"context: {context}, "
            f"query engine answer: {query_engine_answer}").text


if __name__ == '__main__':
    from dotenv import load_dotenv

    load_dotenv()
    mentor = SimpleMentorApplication()
    print(mentor.answer(question="What is the practical task in Module 1. Part 1?"))
