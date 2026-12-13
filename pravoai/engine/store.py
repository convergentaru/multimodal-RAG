"""SQLite storage with isolated corpora, page provenance and FTS5 search."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create the database schema. A DB file is intended for one corpus."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            corpus_id TEXT NOT NULL,
            source_path TEXT NOT NULL,
            filename TEXT NOT NULL,
            title TEXT NOT NULL,
            source_url TEXT NOT NULL DEFAULT '',
            sha256 TEXT NOT NULL,
            file_type TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(corpus_id, source_path)
        );

        CREATE TABLE IF NOT EXISTS pages (
            document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
            page_no INTEGER NOT NULL CHECK(page_no >= 1),
            text TEXT NOT NULL DEFAULT '',
            extraction_method TEXT NOT NULL,
            quality_score REAL NOT NULL DEFAULT 0,
            ocr_confidence REAL,
            status TEXT NOT NULL,
            error_message TEXT NOT NULL DEFAULT '',
            processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(document_id, page_no)
        );

        CREATE TABLE IF NOT EXISTS ingestion_errors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            corpus_id TEXT NOT NULL,
            source_path TEXT NOT NULL,
            error_message TEXT NOT NULL,
            occurred_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
            corpus_id TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            chunk_no INTEGER NOT NULL,
            content TEXT NOT NULL,
            extraction_method TEXT NOT NULL,
            page_status TEXT NOT NULL,
            quality_score REAL NOT NULL DEFAULT 0,
            embedding BLOB,
            embedding_dim INTEGER,
            UNIQUE(document_id, page_start, chunk_no)
        );
        CREATE INDEX IF NOT EXISTS idx_documents_corpus ON documents(corpus_id);
        CREATE INDEX IF NOT EXISTS idx_pages_status ON pages(status);
        CREATE INDEX IF NOT EXISTS idx_chunks_corpus ON chunks(corpus_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
        """
    )
    conn.execute(
        """CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
            chunk_id UNINDEXED, corpus_id UNINDEXED, content,
            tokenize='unicode61 remove_diacritics 2'
        )"""
    )
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def corpus_status(conn: sqlite3.Connection, corpus_id: str) -> dict:
    documents = conn.execute(
        "SELECT COUNT(*) FROM documents WHERE corpus_id = ?", (corpus_id,)
    ).fetchone()[0]
    pages = conn.execute(
        "SELECT status, COUNT(*) AS n FROM pages p JOIN documents d USING(document_id) "
        "WHERE d.corpus_id = ? GROUP BY status ORDER BY status",
        (corpus_id,),
    ).fetchall()
    chunks = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE corpus_id = ?", (corpus_id,)
    ).fetchone()[0]
    errors = conn.execute(
        "SELECT COUNT(*) FROM ingestion_errors WHERE corpus_id = ?", (corpus_id,)
    ).fetchone()[0]
    expected_pages = conn.execute(
        "SELECT COALESCE(SUM(page_count),0) FROM documents WHERE corpus_id = ?", (corpus_id,)
    ).fetchone()[0]
    accounted_pages = conn.execute(
        "SELECT COUNT(*) FROM pages p JOIN documents d USING(document_id) WHERE d.corpus_id = ?",
        (corpus_id,),
    ).fetchone()[0]
    return {
        "corpus_id": corpus_id,
        "documents": int(documents),
        "expected_pages": int(expected_pages),
        "accounted_pages": int(accounted_pages),
        "unaccounted_pages": max(0, int(expected_pages) - int(accounted_pages)),
        "pages": {row["status"]: int(row["n"]) for row in pages},
        "indexed_chunks": int(chunks),
        "ingestion_errors": int(errors),
    }


def connect_db_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open an existing corpus without schema initialization or write access."""
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    from urllib.parse import quote
    uri = f"file:{quote(path.as_posix(), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn
