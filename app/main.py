from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import UPLOAD_DIR
from app.schemas import ChatRequest, ChatResponse, DocumentInfo, Source
from app.services import (
    delete_document,
    generate_answer,
    index_pdf,
    list_documents,
    retrieve,
)

app = FastAPI(
    title="Chat with Documents API",
    description="Ask questions across multiple PDFs using BGE-small, ChromaDB and Gemini.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "chat-with-documents"}


@app.post("/documents/upload", response_model=list[DocumentInfo])
async def upload_documents(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF.")

    uploaded = []
    for upload in files:
        filename = Path(upload.filename or "document.pdf").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{filename} is not a PDF.")

        content = await upload.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"{filename} is empty.")

        temp_path = None
        try:
            with NamedTemporaryFile(
                mode="wb",
                suffix=".pdf",
                dir=UPLOAD_DIR,
                delete=False,
            ) as temp_file:
                temp_file.write(content)
                temp_path = Path(temp_file.name)

            result = index_pdf(temp_path, filename, content)
            uploaded.append(result)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not process {filename}: {exc}")
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    return uploaded


@app.get("/documents", response_model=list[DocumentInfo])
def get_documents():
    return list_documents()


@app.delete("/documents/{document_id}")
def remove_document(document_id: str):
    deleted_chunks = delete_document(document_id)
    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document_id": document_id, "deleted_chunks": deleted_chunks}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        chunks = retrieve(request.question, request.document_id)
        if not chunks:
            raise HTTPException(
                status_code=404,
                detail="No matching document chunks found. Upload a PDF or check the document_id.",
            )

        answer = generate_answer(request.question, chunks)
        sources = [
            Source(
                document_id=chunk["document_id"],
                filename=chunk["filename"],
                page_number=chunk["page_number"],
                text=chunk["text"],
            )
            for chunk in chunks
        ]
        return ChatResponse(answer=answer, sources=sources)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
