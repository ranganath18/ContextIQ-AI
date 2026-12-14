
-- ContextIQ AI: conversation and knowledge-base schema (SQLite dialect)
--
-- The API creates and upgrades these tables automatically on startup
-- (see initialize_database() in app/services/database_service.py).
-- This file is a reference copy. Keep it synchronized with database_service.py.
--
-- PostgreSQL (Neon) uses the same tables with these differences:
--   * messages.id is BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY
--   * there is no PRAGMA / WAL setting
--
-- Timestamps are stored as ISO-8601 UTC strings.

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New Chat',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived_at TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL
        REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
ON messages(conversation_id, created_at);

CREATE INDEX IF NOT EXISTS idx_conversations_archived
ON conversations(archived_at);


-- Knowledge-base document metadata.
-- file_hash is UNIQUE to prevent duplicate document records.

CREATE TABLE IF NOT EXISTS knowledge_documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'processing', 'indexed', 'failed')
    ),
    page_count INTEGER,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);


-- Extracted document chunks and their metadata.

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL
        REFERENCES knowledge_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    start_index INTEGER,
    content TEXT NOT NULL,
    UNIQUE(document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document
ON knowledge_chunks(document_id);
