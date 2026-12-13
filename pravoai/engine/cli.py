"""Command line entry point for the PravoAI local engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ingest import main as ingest_main
from .retrieval import load_query_vector, search
from .store import connect_db, corpus_status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pravoai", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Постраничное извлечение/OCR и локальная индексация")
    ingest.add_argument("args", nargs=argparse.REMAINDER)
    query = sub.add_parser("search", help="Поиск в одном изолированном корпусе")
    query.add_argument("--db", type=Path, required=True)
    query.add_argument("--corpus", required=True)
    query.add_argument("--question", required=True)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--embedding-model", default="")
    status = sub.add_parser("status", help="Сводка полноты обработки корпуса")
    status.add_argument("--db", type=Path, required=True)
    status.add_argument("--corpus", required=True)
    report = sub.add_parser("report", help="Постраничный отчёт, включая список проблемных страниц")
    report.add_argument("--db", type=Path, required=True)
    report.add_argument("--corpus", required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "ingest":
        return ingest_main(args.args)
    conn = connect_db(args.db)
    try:
        if args.command == "status":
            print(json.dumps(corpus_status(conn, args.corpus), ensure_ascii=False, indent=2))
            return 0
        if args.command == "report":
            rows = conn.execute(
                """SELECT d.document_id,d.filename,d.title,d.sha256,d.page_count,
                          p.page_no,p.status,p.extraction_method,p.quality_score,
                          p.ocr_confidence,p.error_message
                   FROM documents d LEFT JOIN pages p USING(document_id)
                   WHERE d.corpus_id=? ORDER BY d.filename,p.page_no""",
                (args.corpus,),
            ).fetchall()
            errors = conn.execute(
                "SELECT source_path,error_message,occurred_at FROM ingestion_errors WHERE corpus_id=? ORDER BY id DESC",
                (args.corpus,),
            ).fetchall()
            documents = conn.execute(
                "SELECT document_id,filename,title,page_count FROM documents WHERE corpus_id=? ORDER BY filename",
                (args.corpus,),
            ).fetchall()
            missing_pages = []
            for document in documents:
                present = {row[0] for row in conn.execute(
                    "SELECT page_no FROM pages WHERE document_id=?", (document["document_id"],)
                ).fetchall()}
                missing = [page_no for page_no in range(1, int(document["page_count"]) + 1) if page_no not in present]
                if missing:
                    missing_pages.append({"filename": document["filename"], "title": document["title"], "missing_page_numbers": missing})
            payload = {
                "summary": corpus_status(conn, args.corpus),
                "pages": [dict(row) for row in rows],
                "problem_pages": [dict(row) for row in rows if row["status"] in {"ocr_required", "low_quality", "failed"}],
                "document_errors": [dict(row) for row in errors],
                "missing_pages": missing_pages,
            }
            target = args.output.expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"report": str(target), "pages": len(payload["pages"]), "problem_pages": len(payload["problem_pages"]), "missing_documents": len(payload["missing_pages"]), "document_errors": len(payload["document_errors"]), "summary": payload["summary"]}, ensure_ascii=False, indent=2))
            return 0
        vector = load_query_vector(args.embedding_model, args.question) if args.embedding_model else None
        results = search(conn, args.question, args.corpus, top_k=args.top_k, query_vector=vector)
        output = {
            "corpus_id": args.corpus,
            "query": args.question,
            "mode": "hybrid_fts5_vector_rrf" if vector is not None else "lexical_fts5",
            "results": [
                {
                    "rank": rank,
                    "title": item["title"],
                    "filename": item["filename"],
                    "source_url": item["source_url"] or None,
                    "page_start": item["page_start"],
                    "page_end": item["page_end"],
                    "chunk_no": item["chunk_no"],
                    "extraction_method": item["extraction_method"],
                    "page_status": item["page_status"],
                    "quality_score": round(float(item["quality_score"]), 3),
                    "lexical_rank": item.get("lexical_rank"),
                    "vector_rank": item.get("vector_rank"),
                    "rrf_score": round(float(item.get("rrf_score", 0.0)), 6),
                    "text": item["content"],
                }
                for rank, item in enumerate(results, start=1)
            ],
            "warning": "Поиск только по выбранному локальному корпусу. Релевантность не доказывает истинность факта или применимость правовой нормы.",
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
