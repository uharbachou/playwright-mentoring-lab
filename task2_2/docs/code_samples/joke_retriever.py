import os
from typing import List

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex, Settings, Document
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.litellm import LiteLLM
from llama_index.vector_stores.chroma import ChromaVectorStore


class JokeRetriever:

    def __init__(self):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.client = chromadb.PersistentClient(
            path="chroma_db")
        self.collection = self.client.get_or_create_collection(
            name="jokes")
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2")
        Settings.llm = LiteLLM(model="azure/gpt-4")
        self.vector_store = ChromaVectorStore(
            chroma_collection=self.collection)
        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store)
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            storage_context=self.storage_context)
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=3,
            vector_store_query_mode="hybrid")
        self.similarity_threshold = 0.2
        self.retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=5,
            alpha=1.0)

    def ask_query_engine(self, query: str) -> str:
        response = self.query_engine.query(query)
        return response.response

    def get_similar_documents(self, query: str) -> List[Document]:
        nodes = [n for n in self.retriever.retrieve(query)
                 if n.score > self.similarity_threshold]

        documents = []
        for node in nodes:
            doc = Document(
                text=node.text,
                metadata={
                    "id": node.node_id,
                    "score": float(node.score),
                    **node.metadata
                }
            )
            documents.append(doc)

        return documents

    def retrieve_context(self, query: str) -> str:
        nodes = [n for n in self.retriever.retrieve(query)
                 if n.score > self.similarity_threshold]
        if not nodes:
            return ""
        context = "\n".join(
            f"[Source {i + 1} ({n.metadata.get('id', 'unnamed')}, Score: {n.score:.2f}]: "
            f"{n.text[:500]}{'...' if len(n.text) > 500 else ''}"
            for i, n in enumerate(nodes)
        )
        return context

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    joke_retriever = JokeRetriever()

    answer = joke_retriever.ask_query_engine("What Deepseek, Grok and ChatGPT are doing in a bar?")
    print(answer)

    context = joke_retriever.retrieve_context("Deepseek, Grok, and ChatGPT walk into a bar. "
                                       "The bartender looks up and says, "
                                       "'Is this some kind of algorithmic joke?")
    print(context)
