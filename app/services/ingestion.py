import bs4
import os
import tempfile
from langchain_community.document_loaders import WebBaseLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.services.vectorstore import get_vectorstore

os.environ["USER_AGENT"] = "DocAssistant/1.0"

# CSS classes used by common doc sites (FastAPI, MkDocs, Starlight, etc.)
_DOC_CONTENT_CLASSES = (
    "md-content",
    "container",
    "main-content",
    "content",
    "markdown",
    "sl-markdown-content",
    "doc-content",
    "theme-doc-markdown",
)


def _load_web_documents(urls: list[str]):
    """Load web pages with progressively broader HTML parsing fallbacks."""
    strategies = [
        dict(parse_only=bs4.SoupStrainer(class_=_DOC_CONTENT_CLASSES)),
        dict(parse_only=bs4.SoupStrainer(name=("main", "article"))),
        dict(parse_only=bs4.SoupStrainer(id=("content", "main-content", "main"))),
        {},  # full page as last resort
    ]

    for bs_kwargs in strategies:
        loader = WebBaseLoader(web_paths=urls, bs_kwargs=bs_kwargs or None)
        docs = loader.load()
        docs = [d for d in docs if d.page_content and d.page_content.strip()]
        if docs:
            return docs

    return []


def ingest_from_urls(urls: list[str]):
    docs = _load_web_documents(urls)
    if not docs:
        raise ValueError(
            "No text content could be extracted from the URL(s). "
            "The page may use an unsupported layout, or try uploading a .md/.txt file instead."
        )
    return _split_and_store(docs)


def _split_and_store(docs, chunk_size: int = 1000, chunk_overlap: int = 100) -> int:
    docs = [d for d in docs if d.page_content and d.page_content.strip()]
    if not docs:
        raise ValueError("No text content available to index.")

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    doc_splits = text_splitter.split_documents(docs)
    if not doc_splits:
        raise ValueError("Document content was too short to create any chunks.")

    vectorstore = get_vectorstore()
    vectorstore.add_documents(doc_splits)
    return len(doc_splits)


def ingest_from_file(file_path: str):
    if file_path.endswith(".md"):
        loader = UnstructuredMarkdownLoader(file_path)
    else:
        loader = TextLoader(file_path)

    docs = loader.load()
    docs = [d for d in docs if d.page_content and d.page_content.strip()]
    if not docs:
        raise ValueError(f"No text content found in file: {file_path}")
    return _split_and_store(docs)


def ingest_from_bytes(content: bytes, filename: str) -> int:
    suffix = os.path.splitext(filename)[1] or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        return ingest_from_file(tmp_path)
    finally:
        os.unlink(tmp_path)


def list_indexed_documents():
    vectorstore = get_vectorstore()
    results = vectorstore.get()
    if not results or not results["metadatas"]:
        return []

    unique_docs = set()
    for meta in results["metadatas"]:
        source = meta.get("source", "Unknown")
        unique_docs.add(source)

    return list(unique_docs)
