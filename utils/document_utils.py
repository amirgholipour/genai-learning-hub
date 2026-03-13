"""
Document loading, splitting, and indexing utilities.
"""
from __future__ import annotations
import os
import tempfile
from pathlib import Path

from langchain_core.documents import Document


# ─────────────────────────────────────────────────────────────────────────────
# Load uploaded file (Gradio returns a temp file path)
# ─────────────────────────────────────────────────────────────────────────────

def load_uploaded_file(file_path: str) -> list[Document]:
    """Auto-detect file type and return LangChain Documents."""
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file_path)
    elif ext in (".doc", ".docx"):
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(file_path)
    elif ext in (".txt", ".md"):
        from langchain_community.document_loaders import TextLoader
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return loader.load()


def load_text_as_doc(text: str) -> list[Document]:
    """Wrap a raw string into a Document list."""
    return [Document(page_content=text, metadata={"source": "user-input"})]


# ─────────────────────────────────────────────────────────────────────────────
# Splitters
# ─────────────────────────────────────────────────────────────────────────────

def split_fixed(docs: list[Document], chunk_size=500, chunk_overlap=50):
    from langchain_text_splitters import CharacterTextSplitter
    splitter = CharacterTextSplitter(chunk_size=chunk_size,
                                     chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def split_recursive(docs: list[Document], chunk_size=500, chunk_overlap=50):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                              chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def split_markdown(docs: list[Document], chunk_size=500, chunk_overlap=50):
    from langchain_text_splitters import MarkdownTextSplitter
    splitter = MarkdownTextSplitter(chunk_size=chunk_size,
                                    chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def split_semantic(docs: list[Document], embeddings, breakpoint_threshold_type="percentile"):
    from langchain_experimental.text_splitter import SemanticChunker
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type=breakpoint_threshold_type,
    )
    return splitter.split_documents(docs)


# ─────────────────────────────────────────────────────────────────────────────
# Vector store builder
# ─────────────────────────────────────────────────────────────────────────────

def build_chroma_store(chunks: list[Document], embeddings, collection_name="demo"):
    """
    Build an in-memory vector store from chunks.

    NOTE: Originally used ChromaDB, but ChromaDB 1.x uses Pydantic v1
    internally which crashes on Python 3.14 with:
        "unable to infer type for attribute 'chroma_server_nofile'"
    Switched to FAISS which has no Pydantic dependency and works on all
    Python versions.  The function name is kept for backward-compatibility
    with existing callers (collection_name is accepted but ignored).
    """
    from langchain_community.vectorstores import FAISS
    return FAISS.from_documents(chunks, embeddings)


def build_faiss_store(chunks: list[Document], embeddings):
    from langchain_community.vectorstores import FAISS
    return FAISS.from_documents(chunks, embeddings)


# ─────────────────────────────────────────────────────────────────────────────
# Chunk summary stats
# ─────────────────────────────────────────────────────────────────────────────

def chunk_stats(chunks: list[Document]) -> dict:
    lengths = [len(c.page_content) for c in chunks]
    if not lengths:
        return {}
    return {
        "count":   len(lengths),
        "avg_len": round(sum(lengths) / len(lengths)),
        "min_len": min(lengths),
        "max_len": max(lengths),
    }


def chunks_to_display(chunks: list[Document], max_show=5) -> str:
    lines = []
    for i, c in enumerate(chunks[:max_show]):
        preview = c.page_content[:200].replace("\n", " ")
        lines.append(f"**Chunk {i+1}** ({len(c.page_content)} chars):\n> {preview}…")
    if len(chunks) > max_show:
        lines.append(f"*… and {len(chunks) - max_show} more chunks.*")
    return "\n\n".join(lines)
