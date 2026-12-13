"""FTS5 + optional vector retrieval combined with Reciprocal Rank Fusion."""
from __future__ import annotations

import re
import sqlite3
from typing import Any

import numpy as np

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _fts_query(query: str) -> str:
    tokens = re.findall(r"[\wА-Яа-яЁё№-]+", query, flags=re.UNICODE)
    unique = list(dict.fromkeys(token for token in tokens if token.strip()))
    if not unique:
        return ""
    return " OR ".join(f'"{token.replace(chr(34), "")}"*' for token in unique[:40])


def lexical_search(conn: sqlite3.Connection, query: str, corpus_id: str, limit: int = 20) -> list[dict[str, Any]]:
    expression = _fts_query(query)
    if not expression:
        return []
    rows = conn.execute(
        """SELECT c.chunk_id,c.document_id,c.corpus_id,c.page_start,c.page_end,c.chunk_no,
                  c.content,c.extraction_method,c.page_status,c.quality_score,
                  d.title,d.filename,d.source_url,bm25(chunk_fts) AS bm25_score
           FROM chunk_fts JOIN chunks c ON c.chunk_id=chunk_fts.chunk_id
           JOIN documents d ON d.document_id=c.document_id
           WHERE chunk_fts MATCH ? AND c.corpus_id=? AND d.corpus_id=?
           ORDER BY bm25_score LIMIT ?""",
        (expression, corpus_id, corpus_id, max(1, min(int(limit), 100))),
    ).fetchall()
    return [dict(row) for row in rows]


def vector_search(conn: sqlite3.Connection, query_vector: np.ndarray, corpus_id: str, limit: int = 20) -> list[dict[str, Any]]:
    query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    rows = conn.execute(
        """SELECT c.chunk_id,c.document_id,c.corpus_id,c.page_start,c.page_end,c.chunk_no,
                  c.content,c.extraction_method,c.page_status,c.quality_score,
                  d.title,d.filename,d.source_url,c.embedding,c.embedding_dim
           FROM chunks c JOIN documents d ON d.document_id=c.document_id
           WHERE c.corpus_id=? AND d.corpus_id=? AND c.embedding IS NOT NULL""",
        (corpus_id, corpus_id),
    ).fetchall()
    scored = []
    for row in rows:
        if int(row["embedding_dim"] or 0) != query_vector.size:
            continue
        stored = np.frombuffer(row["embedding"], dtype=np.float32)
        if stored.size != query_vector.size:
            continue
        item = dict(row)
        item.pop("embedding", None)
        item.pop("embedding_dim", None)
        item["vector_score"] = float(np.dot(query_vector, stored))
        scored.append(item)
    scored.sort(key=lambda item: item["vector_score"], reverse=True)
    return scored[:max(1, min(int(limit), 100))]


def reciprocal_rank_fusion(
    lexical: list[dict[str, Any]], vector: list[dict[str, Any]], *, k: int = 60
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for rank, item in enumerate(lexical, start=1):
        key = item["chunk_id"]
        merged.setdefault(key, dict(item))
        merged[key]["lexical_rank"] = rank
        merged[key]["rrf_score"] = merged[key].get("rrf_score", 0.0) + 1.0 / (k + rank)
    for rank, item in enumerate(vector, start=1):
        key = item["chunk_id"]
        merged.setdefault(key, dict(item))
        merged[key]["vector_rank"] = rank
        merged[key]["rrf_score"] = merged[key].get("rrf_score", 0.0) + 1.0 / (k + rank)
    results = list(merged.values())
    results.sort(key=lambda item: item.get("rrf_score", 0.0), reverse=True)
    return results


def load_query_vector(model_name: str, query: str) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers не установлен; используйте FTS5 или установите optional vector dependencies") from exc
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = min(int(getattr(model, "max_seq_length", 512)), 512)
    vector = model.encode(QUERY_PREFIX + query.strip(), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vector, dtype=np.float32).reshape(-1)


def search(conn: sqlite3.Connection, query: str, corpus_id: str, *, top_k: int = 5, query_vector: np.ndarray | None = None) -> list[dict[str, Any]]:
    lexical = lexical_search(conn, query, corpus_id, limit=max(20, top_k * 4))
    vector = vector_search(conn, query_vector, corpus_id, limit=max(20, top_k * 4)) if query_vector is not None else []
    if vector:
        results = reciprocal_rank_fusion(lexical, vector)
    else:
        results = []
        for rank, item in enumerate(lexical, start=1):
            item["lexical_rank"] = rank
            item["rrf_score"] = 1.0 / (60 + rank)
            results.append(item)
    for result in results:
        result.pop("bm25_score", None)
    return results[:max(1, min(int(top_k), 20))]
