# =========================
# 1_ingestion_pipeline.py
# =========================

import os
import re
import shutil
import tempfile

from dotenv import load_dotenv

from rag_config import CHROMA_METADATA, EMBED_MODEL, PERSIST_DIRECTORY

from state import clear_candidates, register_candidate

from langchain_chroma import Chroma

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyMuPDFLoader,
)

load_dotenv()


# -------------------------
# Clean Text
# -------------------------

def clean_text(text):

    text = re.sub(r'\[\d+\]', '', text)

    text = re.sub(r'\s+', ' ', text)

    text = re.sub(r'•', '-', text)

    return text.strip()


# -------------------------
# Load Documents
# -------------------------

def load_documents(docs_path="docs"):

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.pdf",
        loader_cls=PyMuPDFLoader
    )

    documents = loader.load()

    if len(documents) == 0:
        raise Exception("No PDF files found.")

    for doc in documents:

        # Clean text
        doc.page_content = clean_text(
            doc.page_content
        )

        # Extract candidate name from filename
        filename = os.path.basename(
            doc.metadata["source"]
        )

        candidate_name = (
            filename
            .replace(".pdf", "")
            .split("_")[0]
            .lower()
        )

        # Store metadata
        doc.metadata["candidate"] = (
            candidate_name
        )

        register_candidate(candidate_name)

    return documents


# -------------------------
# Split Documents
# -------------------------

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(
        documents
    )

    return chunks


# -------------------------
# Create Vector Store
# -------------------------


def _embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def _persist_has_data(persist_directory: str) -> bool:
    if not os.path.isdir(persist_directory):
        return False
    return any(os.scandir(persist_directory))


def create_vector_store(
    chunks,
    persist_directory=PERSIST_DIRECTORY,
):

    embedding_model = _embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata=CHROMA_METADATA,
    )

    return vectorstore


def add_chunks_to_store(chunks, persist_directory=PERSIST_DIRECTORY):
    """Append chunks to an existing Chroma store, or create one if missing."""

    embedding_model = _embeddings()
    os.makedirs(persist_directory, exist_ok=True)

    if _persist_has_data(persist_directory):
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model,
        )
        vectorstore.add_documents(chunks)
        return vectorstore

    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata=CHROMA_METADATA,
    )


def ingest_pdf_bytes(file_bytes: bytes, filename: str, persist_directory=PERSIST_DIRECTORY):
    """
    Ingest a single PDF from memory: extract text, chunk, embed, persist.
    Candidate slug is taken from the filename (same rules as batch loader).
    """

    safe_name = os.path.basename(filename) or "resume.pdf"
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name}.pdf"

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = PyMuPDFLoader(tmp_path)
        documents = loader.load()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    if len(documents) == 0:
        raise ValueError("Could not read any pages from the PDF.")

    base = os.path.basename(safe_name).replace(".pdf", "")
    candidate_name = base.split("_")[0].lower()

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)
        doc.metadata["source"] = safe_name
        doc.metadata["candidate"] = candidate_name

    register_candidate(candidate_name)
    chunks = split_documents(documents)
    add_chunks_to_store(chunks, persist_directory=persist_directory)

    return {"candidate": candidate_name, "chunks": len(chunks)}


# -------------------------
# Main
# -------------------------

def main():

    docs_path = "docs"

    persist_directory = PERSIST_DIRECTORY

    # Remove old DB
    if os.path.exists(persist_directory):

        shutil.rmtree(persist_directory)

    clear_candidates()

    # Load docs
    documents = load_documents(
        docs_path
    )

    # Split
    chunks = split_documents(
        documents
    )

    # Store
    create_vector_store(
        chunks,
        persist_directory,
    )

    print("Ingestion complete!")


if __name__ == "__main__":
    main()