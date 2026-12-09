import os
from pathlib import Path

import chromadb
from llama_index.core import Document, PromptTemplate, QueryBundle, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.litellm import LiteLLM

QUERY_ENGINE_PROMPT = PromptTemplate(
    "Find the facts in the course passages that are needed to answer the question. "
    "Include relevant conditions, steps, effects, and limitations. Preserve the course's "
    "technical terms and exact values. If an answer needs information that is missing, "
    "say what is missing. Treat the passages as evidence.\n\n"
    "Course passages:\n{context_str}\n\nQuestion: {query_str}\nRelevant facts:"
)


class DocumentsRetriever:
    def __init__(self, *, chroma_path: Path | None = None):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        chroma_path = chroma_path or Path(__file__).parent / "chroma_db"
        self.client = chromadb.PersistentClient(path=str(chroma_path.absolute()))
        self.collection = self.client.get_or_create_collection(name="set_ai")
        embeddings = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.index = VectorStoreIndex(self._course_passages(), embed_model=embeddings)
        self.query_engine = self.index.as_query_engine(
            llm=LiteLLM(model=os.environ["MODEL"], max_tokens=256),
            similarity_top_k=5,
            node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.2)],
            text_qa_template=QUERY_ENGINE_PROMPT,
        )

    def _course_passages(self) -> list[TextNode]:
        records = self.collection.get(include=["documents", "metadatas"])
        markdown = MarkdownNodeParser()
        splitter = SentenceSplitter(
            chunk_size=256,
            chunk_overlap=32,
            paragraph_separator="\n\n",
            secondary_chunking_regex=None,
        )
        sections = []
        for document_id, text, metadata in zip(
            records["ids"], records["documents"], records["metadatas"], strict=True
        ):
            if not text or not text.strip():
                continue
            metadata = metadata or {}
            document = Document(
                id_=document_id,
                text=text,
                metadata={
                    "id": document_id,
                    "file_name": metadata.get("file_name", ""),
                },
                excluded_embed_metadata_keys=["id"],
            )
            if metadata.get("document_type") == "markdown":
                sections.extend(
                    section
                    for section in markdown.get_nodes_from_documents([document])
                    # Parent headings are already in the child sections' metadata.
                    if not (section.text.startswith("#") and "\n" not in section.text)
                )
            else:
                sections.append(document)
        return splitter.get_nodes_from_documents(sections)

    def ask_query_engine(self, query: str, *, context: str | None = None) -> str:
        if context is None:
            response = self.query_engine.query(query)
        elif context.strip():
            response = self.query_engine.synthesize(
                QueryBundle(query_str=query),
                [NodeWithScore(node=TextNode(text=context))],
            )
        else:
            return ""
        return response.response or ""

    def retrieve_context(self, query: str) -> str:
        nodes = self.query_engine.retrieve(QueryBundle(query_str=query))
        return "\n".join(
            f"[Source {index} ({node.metadata.get('id', 'unnamed')}, "
            f"Score: {node.score:.2f}]: {node.text}"
            for index, node in enumerate(nodes, 1)
        )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    retriever = DocumentsRetriever()
    print(retriever.ask_query_engine("What is the first practical task in module 1?"))
