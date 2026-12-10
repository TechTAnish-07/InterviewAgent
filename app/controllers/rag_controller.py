import os
from pathlib import Path
import tempfile
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from app.rag.embedder import SUPPORTED_EMBEDDING_MODELS
from app.rag.service import RagService
from app.schemas.rag_schema import (
    RagDocInfo,
    RagIngestRequest,
    RagIngestResponse,
    RagQueryRequest,
    RagQueryResponse,
    RagRetrieveRequest,
    RagRetrieveResponse,
)

router = APIRouter(prefix="/rag", tags=["RAG"])

# Why: Module-level service instance can be overridden cleanly in unit tests.
rag_service = RagService()
MAX_FILE_BYTES = int(os.getenv("RAG_MAX_FILE_BYTES", str(5 * 1024 * 1024)))


@router.get("/embedding-models")
async def list_embedding_models():
    return {"models": SUPPORTED_EMBEDDING_MODELS}


@router.post("/ingest", response_model=RagIngestResponse)
async def ingest_document(request: RagIngestRequest):
    try:
        res = await rag_service.ingest_text(
            doc_id=request.doc_id,
            title=request.title,
            text=request.text,
            source=request.source,
            api_key=request.embeddingApiKey or request.apiKey,
            embedding_model=request.embeddingModel,
        )
        return RagIngestResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ingest failed: {e}")


@router.post("/ingest-file", response_model=RagIngestResponse)
async def ingest_uploaded_file(
    file: UploadFile = File(...),
    doc_id: str | None = Form(default=None),
    title: str | None = Form(default=None),
    embedding_api_key: str | None = Form(default=None),
    embedding_model: str | None = Form(default=None),
):
    filename = file.filename or "upload.txt"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Only .pdf, .txt, and .md files are supported.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(data)} bytes). Maximum allowed size is {MAX_FILE_BYTES} bytes.",
        )

    effective_doc_id = (doc_id or Path(filename).stem).strip()
    effective_title = (title or Path(filename).stem).strip()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        res = await rag_service.ingest_file(
            doc_id=effective_doc_id,
            file_path=str(tmp_path),
            title=effective_title,
            api_key=embedding_api_key,
            embedding_model=embedding_model,
        )
        return RagIngestResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ingest failed: {e}")
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/query", response_model=RagQueryResponse)
async def query_knowledge_base(request: RagQueryRequest):
    try:
        res = await rag_service.query(
            question=request.question,
            top_k=request.top_k,
            min_score=request.min_score,
            api_key=request.apiKey,
            embedding_api_key=request.embeddingApiKey or request.apiKey,
            embedding_model=request.embeddingModel,
            model=request.model,
        )
        return RagQueryResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Query failed: {e}")


@router.post("/retrieve", response_model=RagRetrieveResponse)
async def retrieve_chunks(request: RagRetrieveRequest):
    """Retrieve + rerank chunks without generating an answer (used by the voice interviewer)."""
    try:
        res = await rag_service.retrieve(
            query=request.query,
            top_k=request.top_k,
            min_score=request.min_score,
            doc_id=request.doc_id,
            api_key=request.embeddingApiKey or request.apiKey,
            embedding_model=request.embeddingModel,
        )
        return RagRetrieveResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Retrieve failed: {e}")


@router.get("/docs", response_model=list[RagDocInfo])
async def list_documents():
    return [RagDocInfo(**doc) for doc in rag_service.list_documents()]


@router.delete("/docs/{doc_id}")
async def delete_document(doc_id: str):
    deleted = rag_service.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return {"deleted": True, "doc_id": doc_id}
