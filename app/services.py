import hashlib
import uuid
from pathlib import Path

import chromadb
import fitz
from google import genai
from sentence_transformers import SentenceTransformer

from app.config import (
    BGE_MODEL_NAME,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    TOP_K,
)

_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_collection = _client.get_or_create_collection(
    name="document_chunks",
    metadata={"hnsw:space": "cosine"},
)
_embedding_model = None
_gemini_client = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(BGE_MODEL_NAME)
    return _embedding_model


def get_gemini_client():
    global _gemini_client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


def extract_pdf_pages(file_path: Path) -> list[dict]:
    pages = []
    with fitz.open(file_path) as pdf:
        for page_index, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page_number": page_index + 1, "text": text})
    return pages


def split_text(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def make_document_id(filename: str, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{filename}:{digest}"))


def index_pdf(file_path: Path, filename: str, content: bytes) -> dict:
    document_id = make_document_id(filename, content)
    pages = extract_pdf_pages(file_path)
    chunk_records = []

    for page in pages:
        for chunk_index, chunk in enumerate(split_text(page["text"])):
            chunk_records.append({
                "id": f"{document_id}:{page['page_number']}:{chunk_index}",
                "text": chunk,
                "metadata": {
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": page["page_number"],
                },
            })

    if not chunk_records:
        raise ValueError(
            "No extractable text was found. This may be a scanned PDF; OCR is not enabled yet."
        )

    model = get_embedding_model()
    texts = [record["text"] for record in chunk_records]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    _collection.upsert(
        ids=[record["id"] for record in chunk_records],
        documents=texts,
        metadatas=[record["metadata"] for record in chunk_records],
        embeddings=embeddings,
    )

    return {
        "document_id": document_id,
        "filename": filename,
        "chunks": len(chunk_records),
    }


def list_documents() -> list[dict]:
    result = _collection.get(include=["metadatas"])
    grouped = {}
    for metadata in result.get("metadatas") or []:
        if not metadata:
            continue
        doc_id = metadata["document_id"]
        if doc_id not in grouped:
            grouped[doc_id] = {
                "document_id": doc_id,
                "filename": metadata["filename"],
                "chunks": 0,
            }
        grouped[doc_id]["chunks"] += 1
    return sorted(grouped.values(), key=lambda item: item["filename"].lower())


def delete_document(document_id: str) -> int:
    result = _collection.get(
        where={"document_id": document_id},
        include=[],
    )
    ids = result.get("ids", [])
    if ids:
        _collection.delete(ids=ids)
    return len(ids)


def retrieve(question: str, document_id: str | None = None) -> list[dict]:
    model = get_embedding_model()
    # BGE v1.5 uses this retrieval instruction for queries; passages are embedded as-is.
    query = "Represent this sentence for searching relevant passages: " + question
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].tolist()

    count = _collection.count()
    if count == 0:
        return []

    kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": min(TOP_K, count),
        "include": ["documents", "metadatas", "distances"],
    }
    if document_id:
        kwargs["where"] = {"document_id": document_id}

    try:
        result = _collection.query(**kwargs)
    except Exception as exc:
        # Chroma raises when a metadata filter matches no records.
        if document_id and "where" in kwargs:
            return []
        raise exc

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    return [
        {"text": text, **metadata}
        for text, metadata in zip(documents, metadatas)
        if metadata
    ]


def generate_answer(question: str, chunks: list[dict]) -> str:
    client = get_gemini_client()
    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[Source {index}: {chunk['filename']}, page {chunk['page_number']}]\n"
            f"{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""Answer the question using only the supplied document context.
If the answer is not present in the context, say that the uploaded documents do not contain enough information.
Do not invent facts. Cite supporting sources using the source labels, for example [Source 1].

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}
"""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return (response.text or "I could not generate an answer.").strip()
