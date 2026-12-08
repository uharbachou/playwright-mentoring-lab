import os
from pathlib import Path
from typing import List

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex, Settings, Document
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.litellm import LiteLLM
from llama_index.vector_stores.chroma import ChromaVectorStore


class DocumentsRetriever:

    def __init__(self, *, chroma_path: Path | None = None):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        chroma_path = chroma_path or Path(__file__).parent / "chroma_db"
        self.client = chromadb.PersistentClient(
            path=str(chroma_path.absolute()))
        self.collection = self.client.get_or_create_collection(
            name="set_ai")
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2")
        Settings.llm = LiteLLM(model=os.environ["MODEL"])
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

    retriever = DocumentsRetriever()

    answer = retriever.ask_query_engine("What is the first practical task in module 1?")
    print(answer)

    # context = retriever.retrieve_context("Development Guidelines")
    # print(context)
