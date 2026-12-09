import os

import pytest
from ragas.llms import LlamaIndexLLMWrapper
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from ragas import EvaluationDataset
from ragas.testset import TestsetGenerator

from llama_index.llms.litellm import LiteLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from simple_mentor import SimpleMentorApplication
from documents_db import DocumentsDb
from retriever import DocumentsRetriever

from dotenv import load_dotenv

load_dotenv()


@pytest.fixture(scope="session")
def mentor_app():
    return SimpleMentorApplication()


@pytest.fixture(scope="session")
def documents_db():
    return DocumentsDb()


@pytest.fixture(scope="session")
def retriever():
    return DocumentsRetriever()


@pytest.fixture(scope="session")
def evaluator_llm():
    return LlamaIndexLLMWrapper(
        LiteLLM(model=os.environ["MODEL"]))


@pytest.fixture(scope="session")
def evaluator_embeddings():
    return LlamaIndexEmbeddingsWrapper(HuggingFaceEmbedding())


@pytest.fixture(scope='session')
def generator(evaluator_llm, evaluator_embeddings, documents_db, mentor_app, retriever):
    generator = TestsetGenerator(
            llm=evaluator_llm,
            embedding_model=evaluator_embeddings)

    documents = documents_db.get_all_documents_as_llama_docs()
    return generator.generate_with_llamaindex_docs(
            documents=documents,
            testset_size=3)

@pytest.fixture(scope='session')
def evaluation_dataset(generator, mentor_app, retriever):
    samples = []
    for sample in generator.samples:
        user_input = sample.eval_sample.user_input
        context = retriever.retrieve_context(query=user_input)
        query_engine_answer = retriever.ask_query_engine(query=user_input)
        response = mentor_app.answer(question=user_input,
                                         context=context,
                                         query_engine_answer=query_engine_answer)
        reference = sample.eval_sample.reference
        samples.append({
                'user_input': user_input,
                'retrieved_contexts': [context, query_engine_answer],
                'reference': reference,
                'response': response
        })
    return EvaluationDataset.from_list(samples)
