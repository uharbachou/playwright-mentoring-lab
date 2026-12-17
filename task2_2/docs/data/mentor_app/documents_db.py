import base64
from functools import cached_property
from pathlib import Path
from typing import List, Tuple

import chromadb
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from llama_index.core import Document

from object_model import DocumentMetadata, Diagram, PythonCode

class DocumentsDb:

    def __init__(self, collection_name: str = "set_ai", *, chroma_path: Path | None = None):
        chroma_path = chroma_path or Path(__file__).parent / "chroma_db"
        assert chroma_path.exists()
        self.client = chromadb.PersistentClient(
            path=str(chroma_path.absolute()))
        self.collection = self.client.get_or_create_collection(
            name=collection_name)

    @cached_property
    def llm(self) -> ChatGoogleGenerativeAI:
        # Gemini is needed for document ingestion, not for reading the stored corpus.
        return ChatGoogleGenerativeAI(model="gemini-2.5-pro")

    def describe_document(self, document_file: str) -> DocumentMetadata:
        file = Path(document_file)
        contents = Path(document_file).read_text()

        system_message = SystemMessage(
            "You are an expert in document analysis. "
            "Describe document metadata.")

        human_message = HumanMessage(f"Document contents: {contents}, file_name: {file.name}")
        metadata = self.llm.with_structured_output(
            schema=DocumentMetadata).invoke([system_message, human_message])
        print(metadata.model_dump_json(indent=2))
        return metadata

    def describe_diagram(self, image_file: str) -> Diagram:
        with open(image_file, "rb") as image_file:
            encoded_image = base64.b64encode(image_file.read()).decode("utf-8")

        system_message = SystemMessage(
            "You are an expert in computer vision and architecture diagrams. "
            "Describe the image containing the architectural diagram provided. "
            "Understand all elements and their relations. "
            "Generate PlantUML notation for the diagram. ")

        human_message = HumanMessage(
            content=[
                {"type": "text", "text": "Describe this diagram"},
                {"type": "image_url", "image_url": f"data:image/png;base64,{encoded_image}"},
            ]
        )
        diagram = self.llm.with_structured_output(
            schema=Diagram).invoke([system_message, human_message])
        print(diagram.model_dump_json(indent=2))
        return diagram

    def describe_python_file(self, code: str, file_name: str) -> PythonCode:

        system_message = SystemMessage(
            "You are an expert in Python programming. "
            "Describe the Python code provided by the user. "
            "Understand its purpose and structure, "
            "describe all structural elements, "
            "and generate PlantUML notation for a diagram representing the code. "
        )

        human_message = HumanMessage(f"Python code: {code}, file_name: {file_name}")
        code_description = self.llm.with_structured_output(
            schema=PythonCode).invoke([system_message, human_message])
        print(code_description.model_dump_json(indent=2))
        return code_description

    def get_documents(self, folder_path: str) -> Tuple[List[str], List[dict], List[str]]:
        md_files = list(Path(folder_path).glob("**/*.md"))
        png_files = list(Path(folder_path).glob("**/*.png"))
        python_files = list(Path(folder_path).glob("**/*.py"))
        documents = []
        metadatas = []
        ids = []
        current_id = self.collection.count()
        for md_file in md_files:
            current_id += 1
            contents = Path(md_file).read_text()
            documents.append(contents)
            doc_description = self.describe_document(str(md_file.absolute()))
            metadata = doc_description.metadata.model_dump()
            metadata["keywords"] = ", ".join(metadata["keywords"])
            metadata["id"] = str(current_id)
            metadatas.append(metadata)
            ids.append(str(current_id))
        for png_file in png_files:
            current_id += 1
            diagram = self.describe_diagram(str(png_file.absolute()))
            documents.append(diagram.model_dump_json())
            metadata = diagram.metadata.model_dump()
            metadata["keywords"] = ", ".join(metadata["keywords"])
            metadata["id"] = str(current_id)
            metadatas.append(metadata)
            ids.append(str(current_id))
        for python_file in python_files:
            current_id += 1
            code = Path(python_file).read_text()
            code_description = self.describe_python_file(
                code=code,
                file_name=str(python_file.absolute()))
            document = code_description.model_dump_json()
            documents.append(document)
            metadata = code_description.metadata.model_dump()
            metadata['raw_code'] = code
            metadata["keywords"] = ", ".join(metadata["keywords"])
            metadata["id"] = str(current_id)
            metadatas.append(metadata)
            ids.append(str(current_id))
        return documents, metadatas, ids

    def insert_documents(self, folder_path: str):
        documents, metadatas, ids = self.get_documents(folder_path)
        self.collection.add(documents=documents,
                            metadatas=metadatas,
                            ids=ids)

    def find_similar_document(self, query: str, n_results: int = 5) -> List[dict]:
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        return [
            {"id": id_, "document": doc, "metadata": meta, "distance": dist}
            for id_, doc, meta, dist in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
            )
        ]

    def get_all_documents_as_llama_docs(self) -> List[Document]:
        """
        Retrieve all documents from ChromaDB collection and convert to LlamaIndex Documents
        """
        # Get all documents from ChromaDB
        results = self.collection.get()

        llama_documents = []

        for i in range(len(results['ids'])):
            doc_id = results['ids'][i]
            doc_text = results['documents'][i]
            doc_metadata = results['metadatas'][i]

            # Create LlamaIndex Document
            llama_doc = Document(
                text=doc_text,
                id_=doc_id,
                metadata=doc_metadata or {}
            )

            llama_documents.append(llama_doc)

        return llama_documents


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    # DocumentsDb().insert_documents('/Users/mihailbayaryn/PycharmProjects/set-mentoring-program/set-ai/01_1_prompt_engineering')
    # print(DocumentsDb().collection.count())

    # response = DocumentsDb().get_all_documents_as_llama_docs()
    # print(response)
