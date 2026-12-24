from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

from app import create_app
from src.helper import chunk_ids, split_documents
from src.rag import build_answerer


class Fixed(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query, *, run_manager):
        return self.docs


def client(docs):
    answerer = build_answerer(Fixed(docs=docs), FakeListChatModel(responses=["A test answer."]))
    return create_app(answerer).test_client()


def test_answer_with_sources():
    doc = Document(page_content="text", metadata={"source": "a.pdf", "page": 2.0})
    res = client([doc, doc]).post("/chat", json={"message": "hi"})
    assert res.get_json() == {"answer": "A test answer.", "sources": ["a.pdf, p. 2"]}


def test_nothing_retrieved():
    assert client([]).post("/chat", json={"message": "hi"}).get_json()["sources"] == []


def test_bad_input():
    c = client([])
    for body in ({}, {"message": " "}, {"message": 5}, [], {"message": "x" * 1001}):
        assert c.post("/chat", json=body).status_code == 400


def test_page_loads():
    assert client([]).get("/").status_code == 200


def test_chunking_and_ids():
    chunks = split_documents([Document(page_content="word " * 400, metadata={"source": "a.pdf", "page": 1})])
    assert len(chunks) > 1 and all(len(c.page_content) <= 500 for c in chunks)
    assert chunk_ids(chunks) == chunk_ids(chunks)
