import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.main import app
from app.schemas.ingestion import IngestionResult
from app.services import database_service as db
from app.schemas.rag import SourceReference
FAKE_RESULT = IngestionResult(
    intent="order_tracking",
    risk_profile="medium",
    priority="medium",
    requires_action=True,
    summary="User asks where their order is.",
)


def fake_classify(message, usage=None):
    if usage is not None:
        usage.update(input_tokens=300, output_tokens=40, estimated=False)
    return FAKE_RESULT.model_copy(deep=True)


def fake_stream_text(*pieces):
    def fake_stream(result, history=None, current_message=None, usage=None):
        yield from pieces
        if usage is not None:
            usage.update(input_tokens=500, output_tokens=60, estimated=False)

    return fake_stream


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "db_path", tmp_path / "test.db")
    with TestClient(app) as test_client:  # runs startup, which creates the tables
        yield test_client


def test_root_does_not_expose_the_api(client):
    body = client.get("/").json()
    assert body == {"service": "ContextIQ AI API", "status": "running"}
    assert "/api/" not in str(body)


def test_health_reports_status_without_secrets(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database_ok"] is True
    assert isinstance(body["groq_api_key_configured"], bool)
    assert "gsk_" not in response.text


def test_conversations_start_empty_then_list_saved_chat(client):
    assert client.get("/api/conversations").json() == {"items": []}

    session_id = str(uuid4())
    db.add_chat_message(session_id, "user", "Where is my order?")
    items = client.get("/api/conversations").json()["items"]
    assert [item["session_id"] for item in items] == [session_id]

    messages = client.get(f"/api/conversations/{session_id}/messages").json()["items"]
    assert messages[0]["content"] == "Where is my order?"


def test_invalid_conversation_id_is_rejected(client):
    assert client.get("/api/conversations/not-a-uuid/messages").status_code == 400


@pytest.mark.parametrize(
    "body",
    [
        {"message": "   "},
        {"message": "hi", "session_id": "not-a-uuid"},
        {"message": "hi", "extra": "field"},
        {},
    ],
)
def test_analyze_rejects_bad_input_before_calling_the_llm(client, body):
    assert client.post("/api/analyze", json=body).status_code == 422
    assert client.post("/api/analyze/stream", json=body).status_code == 422


def read_events(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_stream_sends_analysis_then_tokens_then_done_and_saves_chat(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(main, "stream_response", fake_stream_text("Let me ", "help ", "you."))

    response = client.post("/api/analyze/stream", json={"message": "Where is my order?"})
    assert response.status_code == 200
    events = read_events(response)

    assert [event["type"] for event in events] == ["analysis", "token", "token", "token", "done"]
    assert events[0]["intent"] == "order_tracking"
    usage = events[-1]["token_usage"]
    assert (usage["input_tokens"], usage["output_tokens"]) == (800, 100)  # both LLM calls added up
    assert usage["classification"]["input_tokens"] == 300
    assert usage["reply"]["output_tokens"] == 60
    assert usage["estimated"] is False
    session_id = events[-1]["session_id"]
    assert events[0]["session_id"] == session_id

    saved = client.get(f"/api/conversations/{session_id}/messages").json()["items"]
    assert [(m["role"], m["content"]) for m in saved] == [
        ("user", "Where is my order?"),
        ("assistant", "Let me help you."),
    ]


def test_incognito_stream_saves_nothing_and_uses_history_from_the_browser(client, monkeypatch):
    seen = {}

    def fake_stream(result, history=None, current_message=None, usage=None):
        seen["history"] = history
        yield "Sure."

    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(main, "stream_response", fake_stream)

    body = {
        "message": "What about the second one?",
        "incognito": True,
        "history": [
            {"role": "user", "content": "I have two orders."},
            {"role": "assistant", "content": "Which one should I look at?"},
        ],
    }
    events = read_events(client.post("/api/analyze/stream", json=body))

    assert events[-1]["type"] == "done"
    assert seen["history"] == body["history"]
    assert client.get("/api/conversations").json() == {"items": []}
    assert client.get(f"/api/conversations/{events[0]['session_id']}/messages").json()["items"] == []


def test_incognito_non_stream_saves_nothing(client, monkeypatch):
    def fake_generate(result, history=None, current_message=None, usage=None):
        usage.update(input_tokens=500, output_tokens=60, estimated=False)
        return "Sure."

    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(main, "generate_response", fake_generate)

    response = client.post("/api/analyze", json={"message": "Hi", "incognito": True})
    assert response.status_code == 200
    assert response.json()["token_usage"]["output_tokens"] == 100
    assert client.get("/api/conversations").json() == {"items": []}


def test_rename_conversation(client):
    session_id = str(uuid4())
    db.add_chat_message(session_id, "user", "Where is my order?")

    response = client.patch(f"/api/conversations/{session_id}", json={"title": "  Order   help  "})
    assert response.status_code == 200
    assert client.get("/api/conversations").json()["items"][0]["title"] == "Order help"

    assert client.patch(f"/api/conversations/{session_id}", json={"title": "   "}).status_code == 422
    assert client.patch(f"/api/conversations/{uuid4()}", json={"title": "x"}).status_code == 404


def test_delete_conversation_removes_its_messages(client):
    session_id = str(uuid4())
    db.add_chat_message(session_id, "user", "Where is my order?")
    db.add_chat_message(session_id, "assistant", "Let me help.")

    assert client.delete(f"/api/conversations/{session_id}").status_code == 204
    assert client.get("/api/conversations").json() == {"items": []}
    assert client.get(f"/api/conversations/{session_id}/messages").json()["items"] == []
    assert client.delete(f"/api/conversations/{session_id}").status_code == 404


def test_history_is_limited_to_12_messages(client):
    history = [{"role": "user", "content": "hi"}] * 13
    response = client.post("/api/analyze/stream", json={"message": "Hi", "incognito": True, "history": history})
    assert response.status_code == 422


def test_stream_reports_error_and_saves_nothing_when_writing_fails(client, monkeypatch):
    def broken_stream(*args, **kwargs):
        yield "Partial "
        raise RuntimeError("connection lost")

    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(main, "stream_response", broken_stream)

    events = read_events(client.post("/api/analyze/stream", json={"message": "Where is my order?"}))
    assert events[-1]["type"] == "error"
    session_id = events[0]["session_id"]
    assert client.get(f"/api/conversations/{session_id}/messages").json()["items"] == []


def test_archive_hides_chat_and_restore_brings_it_back(client):
    session_id = str(uuid4())
    db.add_chat_message(session_id, "user", "Where is my order?")

    archived = client.post(f"/api/conversations/{session_id}/archive")
    assert archived.status_code == 200
    assert "delete_at" in archived.json()
    assert client.get("/api/conversations").json() == {"items": []}

    archive = client.get("/api/conversations/archived").json()
    assert archive["retention_days"] == 30
    assert [item["session_id"] for item in archive["items"]] == [session_id]
    assert client.get(f"/api/conversations/{session_id}/messages").json()["archive"] is not None

    assert client.post(f"/api/conversations/{session_id}/restore").status_code == 200
    assert [item["session_id"] for item in client.get("/api/conversations").json()["items"]] == [session_id]
    assert client.get("/api/conversations/archived").json()["items"] == []
    assert client.get(f"/api/conversations/{session_id}/messages").json()["archive"] is None
    assert client.post(f"/api/conversations/{session_id}/restore").status_code == 404


def test_archived_chats_are_deleted_after_30_days(client):
    old, recent = str(uuid4()), str(uuid4())
    for session_id in (old, recent):
        db.add_chat_message(session_id, "user", "hello")
        client.post(f"/api/conversations/{session_id}/archive")

    # Pretend `old` was archived 31 days ago.
    with db._connect() as conn:
        conn.execute(
            "UPDATE conversations SET archived_at = ? WHERE id = ?",
            ((datetime.now(timezone.utc) - timedelta(days=31)).isoformat(), old),
        )

    items = client.get("/api/conversations/archived").json()["items"]
    assert [item["session_id"] for item in items] == [recent]
    assert client.get(f"/api/conversations/{old}/messages").json()["items"] == []  # messages gone too


def test_writing_in_an_archived_chat_restores_it(client):
    session_id = str(uuid4())
    db.add_chat_message(session_id, "user", "hello")
    client.post(f"/api/conversations/{session_id}/archive")

    db.add_chat_message(session_id, "user", "I'm back")
    assert [item["session_id"] for item in client.get("/api/conversations").json()["items"]] == [session_id]


def test_archive_unknown_chat_returns_404(client):
    assert client.post(f"/api/conversations/{uuid4()}/archive").status_code == 404

# ---------------------------------------------------------------------------
# Production hardening: CORS, health, and clean failures when the database is down
# ---------------------------------------------------------------------------
GOOD_ORIGIN = "http://localhost:5173"


def _database_down(*args, **kwargs):
    raise db.DatabaseUnavailable("down")


def test_cors_allows_the_frontend_including_patch_for_rename(client):
    response = client.options(
        "/api/conversations/abc",
        headers={"Origin": GOOD_ORIGIN, "Access-Control-Request-Method": "PATCH"},
    )
    assert response.headers.get("access-control-allow-origin") == GOOD_ORIGIN
    assert "PATCH" in response.headers.get("access-control-allow-methods", "")


def test_cors_blocks_other_websites(client):
    response = client.options(
        "/api/conversations",
        headers={"Origin": "https://evil-site.com", "Access-Control-Request-Method": "GET"},
    )
    assert response.headers.get("access-control-allow-origin") is None


def test_health_never_leaks_the_api_key(client, monkeypatch):
    monkeypatch.setattr(main, "GROQ_API_KEY", "gsk_super_secret_value")
    response = client.get("/health")
    assert response.json()["groq_api_key_configured"] is True
    assert "gsk_super_secret_value" not in response.text


def test_health_returns_503_when_database_is_down(client, monkeypatch):
    monkeypatch.setattr(main, "check_database", lambda: False)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "error"


@pytest.mark.parametrize(
    "method, path, patched",
    [
        ("get", "/api/conversations", "list_conversations"),
        ("get", "/api/conversations/archived", "list_archived_conversations"),
        ("get", f"/api/conversations/{uuid4()}/messages", "get_conversation_messages"),
        ("post", f"/api/conversations/{uuid4()}/archive", "archive_conversation"),
        ("delete", f"/api/conversations/{uuid4()}", "delete_conversation"),
    ],
)
def test_conversation_routes_return_a_clean_503_when_database_is_down(client, monkeypatch, method, path, patched):
    # get_conversation_messages also calls get_archive_status; make sure that path is covered too
    monkeypatch.setattr(main, patched, _database_down)
    monkeypatch.setattr(main, "get_archive_status", _database_down)
    response = getattr(client, method)(path)
    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]
    assert "down" not in response.json()["detail"].split("temporarily")[0]  # no internal detail


def test_server_still_starts_when_the_database_is_unreachable(monkeypatch):
    monkeypatch.setattr(main, "initialize_database", _database_down)
    with TestClient(app) as test_client:
        assert test_client.get("/").status_code == 200


def test_stream_returns_503_when_history_cannot_be_loaded(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(main, "get_chat_history", _database_down)
    response = client.post("/api/analyze/stream", json={"message": "hi"})
    assert response.status_code == 503


def test_incognito_stream_works_even_when_the_database_is_down(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(main, "stream_response", fake_stream_text("Still ", "works."))
    monkeypatch.setattr(main, "get_chat_history", _database_down)
    monkeypatch.setattr(main, "add_chat_message", _database_down)
    events = read_events(client.post("/api/analyze/stream", json={"message": "hi", "incognito": True}))
    assert events[-1]["type"] == "done"


def test_stream_reports_a_database_error_when_saving_fails(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(main, "stream_response", fake_stream_text("Hello"))
    monkeypatch.setattr(main, "add_chat_message", _database_down)
    events = read_events(client.post("/api/analyze/stream", json={"message": "hi"}))
    assert events[-1]["type"] == "error"
    assert "temporarily unavailable" in events[-1]["detail"]


def test_ai_failure_never_leaks_provider_details(client, monkeypatch):
    def boom(message, usage=None):
        raise RuntimeError("secret provider detail gsk_abc")

    monkeypatch.setattr(main, "analyze_message", boom)
    for path in ("/api/analyze", "/api/analyze/stream"):
        response = client.post(path, json={"message": "hi"})
        assert response.status_code == 502
        assert "secret provider detail" not in response.text

# ---------------------------------------------------------------------------
# Knowledge Base API
# ---------------------------------------------------------------------------

def _mock_document_ingestion(monkeypatch):
    def fake_extract_document_text(file_bytes, content_type, filename):
        return [{"page_number": 1, "text": "Annual leave policy information."}]

    def fake_chunk_document(pages, document_id, filename):
        return [{
            "chunk_id": str(uuid4()),
            "document_id": document_id,
            "filename": filename,
            "chunk_index": 0,
            "page_number": 1,
            "start_index": 0,
            "text": pages[0]["text"],
        }]

    monkeypatch.setattr(main, "extract_document_text", fake_extract_document_text)
    monkeypatch.setattr(main, "chunk_document", fake_chunk_document)
    monkeypatch.setattr(main, "embed_documents", lambda texts: [[0.1, 0.2]])
    monkeypatch.setattr(main, "insert_vectors", lambda chunks, embeddings: None)

def test_knowledge_document_upload_rejects_oversized_file(
    client, monkeypatch
):
    monkeypatch.setattr(main, "MAX_FILE_SIZE", 10)

    def extraction_must_not_run(*args, **kwargs):
        pytest.fail("Extraction must not run for an oversized upload.")

    monkeypatch.setattr(
        main,
        "extract_document_text",
        extraction_must_not_run,
    )

    response = client.post(
        "/api/knowledge/documents",
        files={
            "file": (
                "large.txt",
                b"A" * 11,
                "text/plain",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Document exceeds the 100 MB file-size limit."
    )


def test_knowledge_document_upload_rejects_malformed_file(
    client, monkeypatch
):
    metadata_creation_calls = []

    monkeypatch.setattr(
        main,
        "create_knowledge_document",
        lambda **kwargs: metadata_creation_calls.append(kwargs),
    )

    response = client.post(
        "/api/knowledge/documents",
        files={
            "file": (
                "malformed.pdf",
                b"This is not a valid PDF file.",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "File content is not a valid PDF."
    )

    # Invalid files must be rejected before metadata creation.
    assert metadata_creation_calls == []

def test_knowledge_document_upload_and_duplicate_returns_existing_document(client, monkeypatch):
    _mock_document_ingestion(monkeypatch)
    upload = {
        "file": ("policy.txt", b"Annual leave policy information.", "text/plain")
    }

    first = client.post("/api/knowledge/documents", files=upload)
    assert first.status_code == 201
    first_body = first.json()
    assert first_body["filename"] == "policy.txt"
    assert first_body["content_type"] == "text/plain"
    assert first_body["status"] == "indexed"
    assert first_body["page_count"] == 1
    assert first_body["chunk_count"] == 1

    duplicate = client.post(
        "/api/knowledge/documents",
        files={"file": ("policy.txt", b"Annual leave policy information.", "text/plain")},
    )
    assert duplicate.status_code == 200
    assert duplicate.json()["document_id"] == first_body["document_id"]

def test_knowledge_document_upload_failure_cleans_up_partial_data(
    client, monkeypatch
):
    _mock_document_ingestion(monkeypatch)

    cleanup_calls = {
        "vectors": [],
        "documents": [],
    }

    monkeypatch.setattr(
        main,
        "create_knowledge_document",
        lambda **kwargs: ({"document_id": kwargs["document_id"]}, True),
    )

    monkeypatch.setattr(
        main,
        "update_knowledge_document_status",
        lambda *args, **kwargs: None,
    )

    monkeypatch.setattr(
        main,
        "save_knowledge_chunks",
        lambda *args, **kwargs: None,
    )

    def fail_vector_insertion(*args, **kwargs):
        raise RuntimeError("Simulated vector insertion failure")

    monkeypatch.setattr(
        main,
        "insert_vectors",
        fail_vector_insertion,
    )

    monkeypatch.setattr(
        main,
        "delete_document_vectors",
        lambda document_id: cleanup_calls["vectors"].append(document_id),
    )

    monkeypatch.setattr(
        main,
        "delete_knowledge_document",
        lambda document_id: cleanup_calls["documents"].append(document_id),
    )

    response = client.post(
        "/api/knowledge/documents",
        files={
            "file": (
                "policy.txt",
                b"Annual leave policy information.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Document processing failed. Please try again."
    )

    assert len(cleanup_calls["vectors"]) == 1
    assert len(cleanup_calls["documents"]) == 1

    assert cleanup_calls["vectors"][0] == cleanup_calls["documents"][0]


def test_knowledge_document_list_returns_items(client, monkeypatch):
    _mock_document_ingestion(monkeypatch)
    uploaded = client.post(
        "/api/knowledge/documents",
        files={"file": ("policy.txt", b"Annual leave policy information.", "text/plain")},
    )
    assert uploaded.status_code == 201

    response = client.get("/api/knowledge/documents")
    assert response.status_code == 200
    assert len(response.json()["items"]) == 1
    assert response.json()["items"][0]["document_id"] == uploaded.json()["document_id"]


def test_knowledge_document_delete_removes_document_and_vectors(client, monkeypatch):
    _mock_document_ingestion(monkeypatch)
    monkeypatch.setattr(main, "delete_document_vectors", lambda document_id: 1)
    uploaded = client.post(
        "/api/knowledge/documents",
        files={"file": ("policy.txt", b"Annual leave policy information.", "text/plain")},
    )
    document_id = uploaded.json()["document_id"]

    deleted = client.delete(f"/api/knowledge/documents/{document_id}")
    assert deleted.status_code == 204
    assert client.get("/api/knowledge/documents").json() == {"items": []}


def test_knowledge_document_delete_preserves_metadata_when_vector_deletion_fails(
    client, monkeypatch
):
    document_id = "test-document-id"
    metadata_delete_calls = []

    monkeypatch.setattr(
        main,
        "get_knowledge_document",
        lambda doc_id: {"document_id": document_id}
        if doc_id == document_id
        else None,
    )

    def fail_vector_deletion(doc_id):
        raise RuntimeError("Simulated vector deletion failure")

    monkeypatch.setattr(
        main,
        "delete_document_vectors",
        fail_vector_deletion,
    )

    monkeypatch.setattr(
        main,
        "delete_knowledge_document",
        lambda doc_id: metadata_delete_calls.append(doc_id),
    )

    response = client.delete(
        f"/api/knowledge/documents/{document_id}"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Document could not be deleted. Please try again."
    )

    # Metadata deletion must not happen when vector deletion fails.
    assert metadata_delete_calls == []


def test_knowledge_document_delete_returns_404_for_unknown_id(client, monkeypatch):
    monkeypatch.setattr(main, "delete_document_vectors", lambda document_id: 0)
    response = client.delete(f"/api/knowledge/documents/{uuid4()}")
    assert response.status_code == 404

def test_analyze_uses_knowledge_base_and_returns_sources(client, monkeypatch):
    source = SourceReference(
        source_id="S1",
        document_id="doc-123",
        filename="policy.txt",
        page_number=1,
        chunk_id="chunk-123",
        excerpt="Employees receive 20 annual leave days.",
        score=0.95,
    )

    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(
        main, "retrieve_relevant_chunks",
        lambda message: {"retrieved": True},
    )

    def fake_rag_response(question, retrieval_result, usage=None):
        assert retrieval_result == {"retrieved": True}
        return {
            "answer": "Employees receive 20 annual leave days. [S1]",
            "sources": [source],
        }

    monkeypatch.setattr(main, "generate_rag_response", fake_rag_response)

    response = client.post(
        "/api/analyze",
        json={
            "message": "How many annual leave days?",
            "use_knowledge_base": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["knowledge_base_used"] is True
    assert body["sources"][0]["source_id"] == "S1"


def test_stream_uses_knowledge_base_and_returns_sources(client, monkeypatch):
    source = SourceReference(
        source_id="S1",
        document_id="doc-123",
        filename="policy.txt",
        page_number=1,
        chunk_id="chunk-123",
        excerpt="Employees receive 20 annual leave days.",
        score=0.95,
    )

    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(
        main, "retrieve_relevant_chunks",
        lambda message: {"retrieved": True},
    )

    def fake_rag_response(question, retrieval_result, usage=None):
        assert retrieval_result == {"retrieved": True}
        return {
            "answer": "Employees receive 20 annual leave days. [S1]",
            "sources": [source],
        }

    monkeypatch.setattr(main, "generate_rag_response", fake_rag_response)

    response = client.post(
        "/api/analyze/stream",
        json={
            "message": "How many annual leave days?",
            "use_knowledge_base": True,
        },
    )

    assert response.status_code == 200
    events = read_events(response)

    assert [event["type"] for event in events] == [
        "analysis", "token", "done"
    ]
    assert events[0]["knowledge_base_used"] is True
    assert events[-1]["knowledge_base_used"] is True
    assert events[-1]["sources"][0]["source_id"] == "S1"

@pytest.mark.parametrize(
    "path",
    ["/api/analyze", "/api/analyze/stream"],
)
def test_vector_search_failure_returns_safe_error(client, monkeypatch, path):
    def vector_search_failure(message):
        raise RuntimeError("Vector database unavailable: internal connection details")

    monkeypatch.setattr(main, "analyze_message", fake_classify)
    monkeypatch.setattr(
        main,
        "retrieve_relevant_chunks",
        vector_search_failure,
    )

    response = client.post(
        path,
        json={
            "message": "How many annual leave days?",
            "use_knowledge_base": True,
        },
    )

    if path == "/api/analyze":
        assert response.status_code == 502
        assert "internal connection details" not in response.text
        assert "couldn't answer right now" in response.json()["detail"]
    else:
        assert response.status_code == 200

        events = read_events(response)

        assert events[-1]["type"] == "error"
        assert "couldn't answer right now" in events[-1]["detail"]
        assert "internal connection details" not in response.text
