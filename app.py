import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

MAX_QUESTION_CHARS = 1000


def build_default_answerer():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_pinecone import PineconeVectorStore

    from src.helper import get_embeddings
    from src.rag import build_answerer
    from store_index import INDEX_NAME

    store = PineconeVectorStore.from_existing_index(INDEX_NAME, get_embeddings())
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        google_api_key=os.environ["GEMINI_API_KEY"],
    )
    return build_answerer(store.as_retriever(search_kwargs={"k": 4}), llm)


def create_app(answerer=None):
    app = Flask(__name__)
    if answerer is None:
        load_dotenv()
        answerer = build_default_answerer()

    @app.get("/")
    def index():
        return render_template("chat.html")

    @app.post("/chat")
    def chat():
        body = request.get_json(silent=True)
        message = body.get("message") if isinstance(body, dict) else None
        if not isinstance(message, str) or not message.strip():
            return jsonify(error="Type a question first."), 400
        if len(message) > MAX_QUESTION_CHARS:
            return jsonify(error="That question is too long."), 400
        try:
            return jsonify(answerer(message.strip()))
        except Exception:
            app.logger.exception("chat request failed")
            return jsonify(error="Something went wrong. Try again."), 502

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8080)
