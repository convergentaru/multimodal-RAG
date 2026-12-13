"""Read-only MCP facade for one explicitly selected PravoAI corpus.

Run one server process per SQLite database/corpus. Never point a LAW server and a
private CASE server at the same database or configure the two as one merged index.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .retrieval import QUERY_PREFIX, search
from .store import connect_db_readonly, corpus_status

DB_PATH = Path(os.environ.get("PRAVOAI_CORPUS_DB", "./data/law.sqlite3")).expanduser()
CORPUS_ID = os.environ.get("PRAVOAI_CORPUS_ID", "law").strip()
EMBEDDING_MODEL = os.environ.get("PRAVOAI_EMBEDDING_MODEL", "").strip()


def _query_vector(query: str):
    if not EMBEDDING_MODEL:
        return None
    global _MODEL
    if _MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("sentence-transformers не установлен, удалите PRAVOAI_EMBEDDING_MODEL или установите зависимости") from exc
        _MODEL = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        _MODEL.max_seq_length = min(int(getattr(_MODEL, "max_seq_length", 512)), 512)
    import numpy as np
    vector = _MODEL.encode(QUERY_PREFIX + query.strip(), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vector, dtype=np.float32).reshape(-1)


_MODEL: Any | None = None


def _open() -> sqlite3.Connection:
    if not CORPUS_ID:
        raise RuntimeError("PRAVOAI_CORPUS_ID не задан")
    if not DB_PATH.exists():
        raise RuntimeError(f"Файл локального корпуса не существует: {DB_PATH}")
    conn = connect_db_readonly(DB_PATH)
    corpus_ids = {row[0] for row in conn.execute("SELECT DISTINCT corpus_id FROM documents").fetchall()}
    if corpus_ids and corpus_ids != {CORPUS_ID}:
        conn.close()
        raise RuntimeError(f"База содержит другие корпуса {sorted(corpus_ids)}; MCP-сервер остановлен для предотвращения смешивания данных")
    return conn


def tool_search(query: str, top_k: int = 5) -> str:
    """Search only the corpus bound to this MCP server instance."""
    if not query or not query.strip():
        return json.dumps({"error": "Введите непустой вопрос"}, ensure_ascii=False)
    conn = _open()
    try:
        results = search(conn, query, CORPUS_ID, top_k=top_k, query_vector=_query_vector(query))
        return json.dumps({
            "corpus_id": CORPUS_ID,
            "query": query,
            "retrieval": "hybrid_fts5_vector_rrf" if EMBEDDING_MODEL else "lexical_fts5",
            "results": [
                {
                    "rank": rank,
                    "title": item["title"],
                    "filename": item["filename"],
                    "source_url": item["source_url"] or None,
                    "pages": f"{item['page_start']}-{item['page_end']}",
                    "page_start": item["page_start"],
                    "page_end": item["page_end"],
                    "extraction_method": item["extraction_method"],
                    "page_status": item["page_status"],
                    "quality_score": round(float(item["quality_score"]), 3),
                    "relevance_score": round(float(item.get("rrf_score", 0.0)), 6),
                    "text": item["content"],
                }
                for rank, item in enumerate(results, start=1)
            ],
            "warning": "Поиск выполнен только по локальному корпусу этого MCP-сервера. OCR-фрагменты со статусом ocr_done_review не прошли ручную верификацию.",
        }, ensure_ascii=False, indent=2)
    finally:
        conn.close()


def tool_status() -> str:
    conn = _open()
    try:
        return json.dumps(corpus_status(conn, CORPUS_ID), ensure_ascii=False, indent=2)
    finally:
        conn.close()


def tool_processing_issues(limit: int = 100) -> str:
    conn = _open()
    try:
        rows = conn.execute(
            """SELECT d.filename,p.page_no,p.status,p.extraction_method,
                      p.quality_score,p.ocr_confidence,p.error_message
               FROM pages p JOIN documents d USING(document_id)
               WHERE d.corpus_id=? AND p.status IN ('ocr_required','low_quality','failed')
               ORDER BY d.filename,p.page_no LIMIT ?""",
            (CORPUS_ID, max(1, min(int(limit), 500))),
        ).fetchall()
        errors = conn.execute(
            "SELECT source_path,error_message,occurred_at FROM ingestion_errors WHERE corpus_id=? ORDER BY id DESC LIMIT ?",
            (CORPUS_ID, max(1, min(int(limit), 500))),
        ).fetchall()
        documents = conn.execute(
            "SELECT document_id,filename,page_count FROM documents WHERE corpus_id=? ORDER BY filename",
            (CORPUS_ID,),
        ).fetchall()
        missing_pages = []
        for document in documents:
            present = {row[0] for row in conn.execute(
                "SELECT page_no FROM pages WHERE document_id=?", (document["document_id"],)
            ).fetchall()}
            missing = [page_no for page_no in range(1, int(document["page_count"]) + 1) if page_no not in present]
            if missing:
                missing_pages.append({"filename": document["filename"], "missing_page_numbers": missing})
        return json.dumps({
            "corpus_id": CORPUS_ID,
            "issues": [dict(row) for row in rows],
            "document_errors": [dict(row) for row in errors],
            "missing_pages": missing_pages,
        }, ensure_ascii=False, indent=2)
    finally:
        conn.close()


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit("MCP SDK не установлен. Установите requirements-engine.txt и requirements-mcp.txt.") from exc

    app = FastMCP(
        "PravoAI Local Corpus",
        instructions=(
            "Read-only local legal document search. This server is bound to exactly one corpus. "
            "Always cite the returned document and original page numbers. Distinguish OCR text requiring review "
            "from manually verified text. Do not present search relevance as proof or current legal advice."
        ),
    )

    @app.tool()
    def search_local_corpus(query: str, top_k: int = 5) -> str:
        """Поиск по одному локальному корпусу. Возвращает название, источник, точные страницы, статус извлечения и фрагменты."""
        return tool_search(query, top_k)

    @app.tool()
    def get_corpus_status() -> str:
        """Сводка количества документов, страниц по статусам обработки и поисковых фрагментов."""
        return tool_status()

    @app.tool()
    def get_processing_issues(limit: int = 100) -> str:
        """Список страниц, которым требуется OCR, визуальная проверка или повторная обработка."""
        return tool_processing_issues(limit)

    app.run(transport="stdio")


if __name__ == "__main__":
    main()
