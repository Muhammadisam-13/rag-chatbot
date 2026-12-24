"""Load PDFs, split them into chunks and build the embedding model."""
import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # output size of the model above


def load_pdfs(data_dir: str) -> list[Document]:
    """One Document per page that has text, keeping file name and page number."""
    pages = []
    for path in sorted(Path(data_dir).glob("*.pdf")):
        for number, page in enumerate(PdfReader(path).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Document(page_content=text, metadata={"source": path.name, "page": number}))
    return pages


def split_documents(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 50) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def chunk_ids(chunks: list[Document]) -> list[str]:
    """Stable IDs, so running the indexer again overwrites instead of duplicating."""
    return [
        hashlib.sha256(f"{c.metadata['source']}|{c.metadata['page']}|{c.page_content}".encode()).hexdigest()
        for c in chunks
    ]


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
