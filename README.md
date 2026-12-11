# Chat with Documents

A backend-only multiple-PDF RAG application built with **FastAPI**, **BGE-small**, **ChromaDB**, and **Gemini**.

## Features
- Upload and index multiple text-based PDF documents.
- Extract text page by page and retain source metadata.
- Split text into overlapping chunks.
- Generate 384-dimensional embeddings with `BAAI/bge-small-en-v1.5`.
- Persist embeddings in ChromaDB.
- Ask questions across all uploaded PDFs or restrict retrieval to one document.
- Return source filename and page citations.
- List and delete indexed documents.

> Scanned/image-only PDFs are not OCR-processed in this initial version.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
BGE_MODEL_NAME=BAAI/bge-small-en-v1.5
CHROMA_DIR=./data/chroma
UPLOAD_DIR=./data/uploads
CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=5
```

Run the API from the repository root:

```bash
uvicorn app.main:app --reload
```

Open Swagger UI at http://127.0.0.1:8000/docs.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API and dependency status |
| POST | `/documents/upload` | Upload one or more PDFs |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{document_id}` | Delete a document and its chunks |
| POST | `/chat` | Ask a question about indexed PDFs |

### Upload
Use multipart form data with one or more files under the `files` field.

### Chat request
```json
{
  "question": "What is the payment due date?",
  "document_id": null
}
```

Set `document_id` to restrict retrieval to a specific uploaded PDF. Leave it null to search all documents.

## Notes
- The first BGE model load downloads model files and requires internet access.
- ChromaDB and uploaded PDFs are persisted under `data/`.
- Do not commit your `.env` file or API keys.
- This is a starter implementation; add OCR, authentication, file-size limits, and retrieval evaluation before production deployment.
