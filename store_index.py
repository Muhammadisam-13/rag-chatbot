"""Build the Pinecone index from the PDFs in data/."""
import os
import sys

from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src.helper import EMBEDDING_DIMENSION, chunk_ids, get_embeddings, load_pdfs, split_documents

INDEX_NAME = "medical-chatbot"


def main():
    load_dotenv()
    chunks = split_documents(load_pdfs("data"))
    if not chunks:
        sys.exit("No text found. Put text-based PDFs in data/ and run again.")

    client = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if not client.has_index(INDEX_NAME):
        client.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    store = PineconeVectorStore(index_name=INDEX_NAME, embedding=get_embeddings())
    store.add_documents(chunks, ids=chunk_ids(chunks))
    print(f"Indexed {len(chunks)} chunks into '{INDEX_NAME}'.")


if __name__ == "__main__":
    main()
