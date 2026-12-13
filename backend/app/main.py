import json
import logging
import hashlib
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from app.config import ALLOWED_ORIGINS, ARCHIVE_RETENTION_DAYS, GROQ_API_KEY, GROQ_MODEL
from app.schemas.assistant import AssistantResult, TokenUsage
from app.schemas.ingestion import IngestionRequest, RenameRequest
from app.schemas.rag import DocumentUploadResult
from app.services.database_service import (
    DatabaseUnavailable,
    add_chat_message,
    archive_conversation,
    check_database,
    database_kind,
    delete_conversation,
    get_archive_status,
    get_chat_history,
    get_conversation_messages,
    initialize_database,
    list_archived_conversations,
    list_conversations,
    purge_expired_archives,
    rename_conversation,
    restore_conversation,
    create_knowledge_document,
    delete_knowledge_document,
    get_knowledge_document,
    list_knowledge_documents,
    save_knowledge_chunks,
    update_knowledge_document_status,
)
from app.services.llm_service import analyze_message
from app.services.response_service import generate_response, stream_response
from app.services.retrieval_service import retrieve_relevant_chunks
from app.services.rag_response_service import generate_rag_response
from app.utils.token_counter import estimate_tokens
from app.services.document_extraction_service import extract_document_text
from app.services.document_chunking_service import chunk_document
from app.services.embedding_service import embed_documents
from app.services.vector_store_service import (
    delete_document_vectors,
    initialize_vector_store,
    insert_vectors,
)
from app.services.document_extraction_service import (
    MAX_FILE_SIZE,
    extract_document_text,
)

logger = logging.getLogger(__name__)

# Shown to end users. The real cause goes to the server log, never to the browser.
USER_ERROR = "The assistant couldn't answer right now. Please try again in a moment."
DB_ERROR = "The chat history service is temporarily unavailable. Please try again in a moment."


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the existing chat database.
    try:
        initialize_database()
        purge_expired_archives()
    except DatabaseUnavailable as exc:
        logger.error("Database not ready at startup: %s", exc.__cause__ or exc)

    # Initialize the dedicated RAG vector database.
    try:
        initialize_vector_store()
    except Exception as exc:
        logger.error("Vector store not ready at startup: %s", exc)

    yield


app = FastAPI(
    title="ContextIQ AI API",
    description="AI-powered message analysis and contextual assistance.",
    version="4.0.0",
    lifespan=lifespan,
)

# Only the websites listed in ALLOWED_ORIGINS (backend/.env locally, Render settings in
# production) may call this API from a browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(DatabaseUnavailable)
async def database_unavailable_handler(request: Request, exc: DatabaseUnavailable):
    return JSONResponse(status_code=503, content={"detail": DB_ERROR})


def _check_conversation_id(session_id: str) -> None:
    try:
        UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.")


@app.get("/")
def root():
    """Public landing response: confirms the service is up without listing the API."""
    return {"service": app.title, "status": "running"}


@app.get("/health")
def health_check(response: Response):
    """Cheap check for Render and the frontend: never calls the LLM or returns secrets."""
    database_ok = check_database()
    if not database_ok:
        response.status_code = 503
    return {
        "status": "ok" if database_ok else "error",
        "message": "ContextIQ AI API is running",
        "database": database_kind(),
        "database_ok": database_ok,
        "groq_api_key_configured": bool(GROQ_API_KEY),  # true/false only, never the key
        "model": GROQ_MODEL,
    }


# ---------- Conversations (sidebar, archive, rename, delete) ----------


@app.get("/api/conversations")
def conversations():
    purge_expired_archives()  # the 30-day clean-up runs whenever chats are listed
    return {"items": list_conversations()}


@app.get("/api/conversations/archived")
def archived_conversations():
    purge_expired_archives()
    return {"retention_days": ARCHIVE_RETENTION_DAYS, "items": list_archived_conversations()}


@app.get("/api/conversations/{session_id}/messages")
def conversation_messages(session_id: str):
    _check_conversation_id(session_id)
    return {
        "session_id": session_id,
        "archive": get_archive_status(session_id),  # null unless the chat is archived
        "items": get_conversation_messages(session_id),
    }


@app.post("/api/conversations/{session_id}/archive")
def archive(session_id: str):
    _check_conversation_id(session_id)
    if not archive_conversation(session_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"session_id": session_id, **get_archive_status(session_id)}


@app.post("/api/conversations/{session_id}/restore")
def restore(session_id: str):
    _check_conversation_id(session_id)
    if not restore_conversation(session_id):
        raise HTTPException(status_code=404, detail="This chat isn't in the archive.")
    return {"session_id": session_id, "restored": True}


@app.patch("/api/conversations/{session_id}")
def rename(session_id: str, body: RenameRequest):
    _check_conversation_id(session_id)
    if not rename_conversation(session_id, body.title):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"session_id": session_id, "title": body.title}


@app.delete("/api/conversations/{session_id}", status_code=204)
def delete(session_id: str):
    _check_conversation_id(session_id)
    if not delete_conversation(session_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return Response(status_code=204)


# ---------- Knowledge Base API ----------


@app.post(
    "/api/knowledge/documents",
    response_model=DocumentUploadResult,
    status_code=201,
)
async def upload_knowledge_document(
    response: Response,
    file: UploadFile = File(...),
):
    filename = file.filename or ""
    mime_type = file.content_type or ""

    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Document exceeds the 100 MB file-size limit.",
        )

    # Phase 2 validation and extraction.
    try:
        pages = extract_document_text(
            file_bytes=file_bytes,
            content_type=mime_type,
            filename=filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    document_type = filename.rsplit(".", 1)[-1].upper()
    document_id = str(uuid4())
    document_type = filename.rsplit(".", 1)[-1].upper()

    document, created = create_knowledge_document(
        document_id=document_id,
        filename=filename,
        content_type=mime_type,
        file_hash=file_hash,
        page_count=len(pages) or None,
    )

    # A duplicate hash returns the existing record without re-embedding it.
    if not created:
        response.status_code = 200
        return DocumentUploadResult.model_validate({
        key: document[key]
        for key in DocumentUploadResult.model_fields
         })

    try:
        update_knowledge_document_status(document_id, "processing")

        chunks = chunk_document(
            pages=pages,
            document_id=document_id,
            filename=filename,
        )
        embeddings = embed_documents([chunk["text"] for chunk in chunks])

        save_knowledge_chunks(document_id, chunks)
        insert_vectors(chunks, embeddings)

        update_knowledge_document_status(
            document_id,
            "indexed",
            chunk_count=len(chunks),
        )

        indexed_document = get_knowledge_document(document_id)
        if indexed_document is None:
            raise RuntimeError("Indexed document record was not found.")

        return DocumentUploadResult.model_validate({
            key: indexed_document[key]
            for key in DocumentUploadResult.model_fields
        })

    except Exception as exc:
        # Do not log document contents or exception text.
        logger.error(
            "Document ingestion failed for %s (%s).",
            document_id,
            type(exc).__name__,
        )

        # Best-effort cleanup of any partially persisted data.
        try:
            delete_document_vectors(document_id)
        except Exception as cleanup_exc:
            logger.error(
                "Vector cleanup failed for %s (%s).",
                document_id,
                type(cleanup_exc).__name__,
            )

        try:
            delete_knowledge_document(document_id)
        except Exception as cleanup_exc:
            logger.error(
                "Document cleanup failed for %s (%s).",
                document_id,
                type(cleanup_exc).__name__,
            )

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Please try again.",
        ) from exc


@app.get("/api/knowledge/documents")
def get_knowledge_documents():
    documents = list_knowledge_documents()
    return {
    "items": [
        DocumentUploadResult.model_validate({
            key: document[key]
            for key in DocumentUploadResult.model_fields
        }).model_dump()
        for document in documents
    ]
}


@app.delete(
    "/api/knowledge/documents/{document_id}",
    status_code=204,
)
def remove_knowledge_document(document_id: str):
    document = get_knowledge_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        # Remove vectors first; keep metadata if the vector deletion fails.
        delete_document_vectors(document_id)

        if not delete_knowledge_document(document_id):
            raise HTTPException(status_code=404, detail="Document not found.")

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Document deletion failed for %s (%s).",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Document could not be deleted. Please try again.",
        ) from exc

    return Response(status_code=204)


# ---------- Chat (normal, incognito, streaming) ----------


def _read_request(request: IngestionRequest) -> tuple[str, str]:
    """The cleaned message and a valid session id (new one if the browser sent none)."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")
    session_id = request.session_id or str(uuid4())
    try:
        UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="session_id must be a valid UUID.")
    return message, session_id


def _classify_and_load_history(request: IngestionRequest, message: str, session_id: str, usage: dict):
    """Classify the message, and load the history to send to the LLM.

    Normal mode reads history from the database. Incognito mode never touches the
    database: the browser sends the recent messages along with each request instead.
    `usage` is filled with the classification call's token counts.
    """
    result = analyze_message(message, usage=usage)
    result.token_metadata.estimated_input_tokens = estimate_tokens(message)
    if request.incognito:
        history = [turn.model_dump() for turn in request.history]
    else:
        history = get_chat_history(session_id)
    return result, history


def _save_exchange(request: IngestionRequest, session_id: str, message: str, answer: str) -> None:
    if request.incognito:
        return  # incognito: nothing is stored
    # Saved only after the LLM succeeded, so a failed or stopped reply leaves no half-saved turn.
    add_chat_message(session_id, "user", message)
    add_chat_message(session_id, "assistant", answer)

@app.post("/api/analyze", response_model=AssistantResult)
def analyze(request: IngestionRequest):
    message, session_id = _read_request(request)
    classify_usage, reply_usage = {}, {}

    try:
        result, history = _classify_and_load_history(
            request, message, session_id, classify_usage
        )

        if request.use_knowledge_base:
            retrieval_result = retrieve_relevant_chunks(message)

            rag_result = generate_rag_response(
                question=message,
                retrieval_result=retrieval_result,
                usage=reply_usage,
            )

            response_markdown = rag_result["answer"]
            sources = rag_result["sources"]
        else:
            response_markdown = generate_response(
                result,
                history=history,
                current_message=message,
                usage=reply_usage,
            )
            sources = []

        _save_exchange(request, session_id, message, response_markdown)

        result_data = result.model_dump()
        result_data["knowledge_base_used"] = request.use_knowledge_base
        result_data["sources"] = sources

        return AssistantResult(
            **result_data,
            session_id=session_id,
            response_markdown=response_markdown,
            token_usage=TokenUsage.combine(classify_usage, reply_usage),
        )

    except DatabaseUnavailable:
        raise  # handled above -> clean 503
    except ValidationError as exc:
        logger.error("Validation failed for session %s: %s", session_id, exc)
        raise HTTPException(status_code=502, detail=USER_ERROR) from exc
    except Exception as exc:
        logger.error("Request failed for session %s: %s", session_id, exc)
        raise HTTPException(status_code=502, detail=USER_ERROR) from exc

def _event(payload: dict) -> str:
    """One streaming event = one line of JSON (NDJSON)."""
    return json.dumps(payload, ensure_ascii=False) + "\n"


@app.post("/api/analyze/stream")
def analyze_stream(request: IngestionRequest):
    """Stream normal chat or return a grounded RAG answer through NDJSON events."""

    message, session_id = _read_request(request)
    classify_usage, reply_usage = {}, {}

    # Classification runs before streaming starts.
    try:
        result, history = _classify_and_load_history(
            request, message, session_id, classify_usage
        )
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        logger.error("Classification failed for session %s: %s", session_id, exc)
        raise HTTPException(status_code=502, detail=USER_ERROR) from exc

    def events():
        analysis_data = result.model_dump()
        analysis_data["knowledge_base_used"] = request.use_knowledge_base

        yield _event({
            "type": "analysis",
            **analysis_data,
            "session_id": session_id,
        })

        try:
            sources = []

            if request.use_knowledge_base:
                retrieval_result = retrieve_relevant_chunks(message)

                rag_result = generate_rag_response(
                    question=message,
                    retrieval_result=retrieval_result,
                    usage=reply_usage,
                )

                answer = rag_result["answer"].strip()
                sources = [
                    source.model_dump() for source in rag_result["sources"]
                ]

                if not answer:
                    raise ValueError("The LLM returned an empty RAG response.")

                yield _event({"type": "token", "text": answer})

            else:
                parts = []

                for text in stream_response(
                    result,
                    history=history,
                    current_message=message,
                    usage=reply_usage,
                ):
                    parts.append(text)
                    yield _event({"type": "token", "text": text})

                answer = "".join(parts).strip()

                if not answer:
                    raise ValueError("The LLM returned an empty response.")

            # Save only after the complete answer has been generated.
            _save_exchange(request, session_id, message, answer)

            token_usage = TokenUsage.combine(
                classify_usage, reply_usage
            )

            yield _event({
                "type": "done",
                "session_id": session_id,
                "token_usage": token_usage.model_dump(),
                "knowledge_base_used": request.use_knowledge_base,
                "sources": sources,
            })

        except DatabaseUnavailable:
            yield _event({"type": "error", "detail": DB_ERROR})

        except Exception as exc:
            logger.error(
                "Streaming failed for session %s: %s",
                session_id,
                exc,
            )
            yield _event({"type": "error", "detail": USER_ERROR})

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
