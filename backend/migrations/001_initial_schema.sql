CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS profiles (
    firebase_uid TEXT PRIMARY KEY
        CHECK (char_length(firebase_uid) BETWEEN 1 AND 128),
    display_name TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_uid TEXT NOT NULL
        REFERENCES profiles(firebase_uid) ON DELETE CASCADE,
    original_filename TEXT NOT NULL
        CHECK (char_length(original_filename) BETWEEN 1 AND 255),
    storage_path TEXT NOT NULL,
    file_type TEXT NOT NULL
        CHECK (file_type IN ('pdf', 'docx', 'txt')),
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (owner_uid, id),
    UNIQUE (owner_uid, storage_path)
);

CREATE UNIQUE INDEX IF NOT EXISTS documents_owner_filename_ci_idx
    ON documents (owner_uid, lower(original_filename));

CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_uid TEXT NOT NULL
        REFERENCES profiles(firebase_uid) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    content TEXT NOT NULL CHECK (char_length(content) > 0),
    page_number INTEGER CHECK (page_number IS NULL OR page_number > 0),
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    embedding extensions.vector(384) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT document_chunks_document_owner_fkey
        FOREIGN KEY (owner_uid, document_id)
        REFERENCES documents(owner_uid, id) ON DELETE CASCADE,
    UNIQUE (owner_uid, document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS document_chunks_owner_document_idx
    ON document_chunks (owner_uid, document_id);

CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx
    ON document_chunks
    USING hnsw (embedding extensions.vector_cosine_ops);

CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_uid TEXT NOT NULL
        REFERENCES profiles(firebase_uid) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT conversations_document_owner_fkey
        FOREIGN KEY (owner_uid, document_id)
        REFERENCES documents(owner_uid, id) ON DELETE CASCADE,
    UNIQUE (owner_uid, document_id),
    UNIQUE (owner_uid, id)
);

CREATE TABLE IF NOT EXISTS messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_uid TEXT NOT NULL
        REFERENCES profiles(firebase_uid) ON DELETE CASCADE,
    conversation_id UUID NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL CHECK (char_length(content) > 0),
    response JSONB,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT messages_conversation_owner_fkey
        FOREIGN KEY (owner_uid, conversation_id)
        REFERENCES conversations(owner_uid, id) ON DELETE CASCADE,
    UNIQUE (owner_uid, conversation_id, position)
);

ALTER TABLE profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE messages ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE profiles, documents, document_chunks, conversations, messages
    FROM PUBLIC, anon, authenticated;
