# CourseMate AI

CourseMate AI lets you upload a PDF and ask questions about its contents. It searches the document for relevant passages and asks Google Gemini to answer using that context, with PDF page references.

## Features

- Streamlit web interface with streamed answers.
- Configurable PDF chunk size, overlap, and number of passages to retrieve.
- Local PDF indexing with Chroma and sentence-transformer embeddings.
- Gemini-powered question answering grounded in the uploaded PDF.

## Requirements

- Python
- A Google Gemini API key
- Internet access for the first run, when the embedding model is downloaded

## Setup

From the project directory, create and activate a virtual environment in PowerShell, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project directory and add your Google API key:

```text
GOOGLE_API_KEY=your_google_gemini_api_key
```

The app reads the key from `.env`; it is not entered in the UI. Keep the key private. `.env` is excluded from Git by `.gitignore`, so do not remove that protection or commit the file.

The Hugging Face embedding model is downloaded on first use. A Hugging Face token is optional; setting `HF_TOKEN` can help with Hub rate limits.

## Run the web app

```powershell
streamlit run rag_streamlit.py
```

In the app:

1. Upload a PDF in the sidebar.
2. Adjust chunking or retrieval settings if needed.
3. Select **Index PDF** and wait for indexing to finish.
4. Ask a question in the chat box.

The PDF must be indexed in the current Streamlit session before you can ask questions. If you restart the app, upload and index it again.

## Command-line usage

The command-line script indexes a PDF and answers one question:

```powershell
python rag_basic.py "path\to\document.pdf" "What is the main topic?"
```

It also requires `GOOGLE_API_KEY` to be set in `.env`.

## Notes

- The Gemini model is configured in `rag_core.py`.
- The local Chroma index is stored in `chroma_db/`; this directory is excluded from Git.
- Questions and retrieved PDF passages are sent to the Gemini API to generate answers. Avoid using documents whose contents you are not permitted to share with that service.
