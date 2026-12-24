# Medical Chatbot

A retrieval-augmented (RAG) chatbot that answers medical information questions from your own PDFs,
and shows which pages it used. Flask, LangChain, Pinecone, MiniLM embeddings and Gemini.
It is a learning project and not medical advice.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env   (then add your keys)
# put PDFs in data/
python store_index.py
python app.py                    # open http://localhost:8080
```

## Tests

`python -m pytest` uses fake retriever and model objects, so no API keys are needed.

## How it works

`store_index.py` reads each PDF page, splits it into 500-character chunks with 50 overlap,
embeds them and upserts them with content-based IDs, so re-running does not duplicate them.
For each question, `src/rag.py` retrieves 4 chunks and asks Gemini to answer only from those.
