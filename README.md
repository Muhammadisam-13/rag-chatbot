# Medical Chatbot

Medical Chatbot is a Flask-based retrieval-augmented generation (RAG) project that answers medical questions from a Pinecone vector index built from PDF documents. It uses LangChain, Hugging Face sentence embeddings, Google Gemini, and a simple browser UI.

## What’s in this project

- `app.py` starts the Flask app and serves the chat UI.
- `store_index.py` loads PDFs from `data/`, splits them into chunks, creates embeddings, and stores them in Pinecone.
- `src/helper.py` contains document loading, chunking, and embedding helpers.
- `src/prompt.py` defines the system prompt used for answer generation.
- `templates/chat.html` is the frontend chat page.
- `static/style.css` provides the UI styling.
- `research/trials.ipynb` appears to contain the original notebook experiments used to assemble the RAG pipeline.

## Tech Stack

- Python 3.10+
- Flask
- LangChain
- Pinecone Vector Database
- Google Gemini via `langchain-google-genai`
- Hugging Face `sentence-transformers`
- PyPDF for reading PDFs

## Project Structure

```text
medical_chatbot/
├── app.py
├── requirements.txt
├── setup.py
├── store_index.py
├── data/
├── research/
│   └── trials.ipynb
├── src/
│   ├── helper.py
│   └── prompt.py
├── static/
│   └── style.css
└── templates/
	└── chat.html
```

## Prerequisites

Before running the project, make sure you have:

- Python installed
- A Pinecone account and API key
- A Google Gemini API key
- PDF files placed in the `data/` folder

## Environment Variables

Create a `.env` file in the project root with the following values:

```env
PINECONE_API_KEY=your_pinecone_api_key
GEMINI_API_KEY=your_gemini_api_key
```

## Setup From Scratch

Follow these steps to go from a fresh clone to a running local setup.

1. Clone the repository and open the project folder.
2. Create a virtual environment.

```bash
python -m venv .venv
```

3. Activate the virtual environment.

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

4. Install dependencies.

```bash
pip install -r requirements.txt
```

5. Add your API keys to `.env` as shown above.
6. Put your medical PDF documents into the `data/` directory.

## Build the Pinecone Index

Before the chatbot can retrieve answers, the vector index must be created from your PDF documents.

Run:

```bash
python store_index.py
```

This script:

- loads every PDF in `data/`
- removes extra metadata and keeps the source field
- splits the text into chunks
- creates `all-MiniLM-L6-v2` embeddings
- creates the Pinecone index named `medical-chatbot` if it does not already exist
- uploads the document chunks to Pinecone

## Run the App

Start the Flask server with:

```bash
python app.py
```

Then open the app in your browser at:

```text
http://localhost:8080
```

## Notes on the Current Runtime Flow

The current Flask entrypoint loads the Pinecone vector store and serves the UI. The frontend in `templates/chat.html` is already prepared to send messages to a `/chat` endpoint, so the project is intended to function as a full chat application once the backend response route is wired in.

If you are extending the app, the expected flow is:

1. Load the embeddings and connect to the existing Pinecone index.
2. Build the retrieval chain using the Gemini chat model and the prompt in `src/prompt.py`.
3. Expose a `/chat` POST endpoint that accepts a user message and returns the model response as JSON.

## Troubleshooting

- If the app cannot connect to Pinecone, verify `PINECONE_API_KEY` and the index name `medical-chatbot`.
- If Gemini requests fail, verify `GEMINI_API_KEY` and that the API key is active.
- If `store_index.py` cannot find documents, confirm that `data/` contains one or more `.pdf` files.
- If dependencies fail to install, recreate the virtual environment and reinstall from `requirements.txt`.

## License

No license file is currently included in this repository.
