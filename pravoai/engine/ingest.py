"""Page-aware, resumable ingestion for PDF/TXT/Markdown/HTML files."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .store import connect_db

SUPPORTED = {".pdf", ".txt", ".md", ".html", ".htm"}
FINAL_PAGE_STATUSES = {"native_text_ok", "ocr_done_review", "verified", "low_quality"}
RETRY_PAGE_STATUSES = {"ocr_required", "failed"}


@dataclass
class PageResult:
    page_no: int
    text: str
    extraction_method: str
    quality_score: float
    ocr_confidence: float | None
    status: str
    error_message: str = ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\ufeff", " ")
    text = re.sub(r"[\t\r ]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def assess_text_quality(text: str) -> float:
    """Heuristic 0..1 score; never represents verified transcription accuracy."""
    clean = normalize_text(text)
    if not clean:
        return 0.0
    non_space = [c for c in clean if not c.isspace()]
    if not non_space:
        return 0.0
    useful = sum(c.isalnum() for c in non_space) / len(non_space)
    words = re.findall(r"[\wА-Яа-яЁё]+", clean, flags=re.UNICODE)
    word_component = min(len(words) / 18.0, 1.0)
    length_component = min(len(clean) / 300.0, 1.0)
    weird = sum((not c.isalnum()) and c not in ".,:;!?()[]{}«»\"'/%№–—-+" for c in non_space) / len(non_space)
    return max(0.0, min(1.0, 0.35 * useful + 0.25 * word_component + 0.20 * length_component + 0.20 * (1.0 - weird)))


def is_acceptable_native_text(text: str, score: float) -> bool:
    words = re.findall(r"[\wА-Яа-яЁё]+", text, flags=re.UNICODE)
    return len(text.strip()) >= 55 and len(words) >= 8 and score >= 0.57


def _get_ocr_languages(requested: str) -> str:
    try:
        import pytesseract
        installed = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Tesseract недоступен: {exc}") from exc
    missing = [lang for lang in requested.split("+") if lang not in installed]
    if missing:
        raise RuntimeError(f"Не установлены языки Tesseract: {', '.join(missing)}")
    return requested


def _ocr_pixmap(pixmap: Any, languages: str) -> tuple[str, float]:
    try:
        from io import BytesIO
        from PIL import Image
        import pytesseract
        from pytesseract import Output

        image = Image.open(BytesIO(pixmap.tobytes("png")))
        data = pytesseract.image_to_data(image, lang=languages, config="--psm 3", output_type=Output.DICT)
        text = normalize_text(" ".join(part for part in data.get("text", []) if part.strip()))
        confidences = []
        for raw in data.get("conf", []):
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if value >= 0:
                confidences.append(value / 100.0)
        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        return text, confidence
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Ошибка OCR: {exc}") from exc


def pdf_page_count(path: Path) -> int:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("Для обработки PDF установите PyMuPDF: pip install pymupdf") from exc
    try:
        with fitz.open(path) as pdf:
            count = pdf.page_count
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Не удалось открыть PDF: {exc}") from exc
    if count < 1:
        raise RuntimeError("PDF не содержит страниц")
    return count


def iter_pdf_pages(
    path: Path, *, page_numbers: set[int] | None = None,
    use_ocr: bool = True, ocr_lang: str = "rus+eng", dpi: int = 220,
) -> Iterator[PageResult]:
    """Yield one page at a time so callers can checkpoint each result to SQLite."""
    import fitz

    with fitz.open(path) as pdf:
        ocr_error = ""
        languages = ""
        if use_ocr:
            try:
                languages = _get_ocr_languages(ocr_lang)
            except RuntimeError as exc:
                ocr_error = str(exc)

        for index in range(pdf.page_count):
            page_no = index + 1
            if page_numbers is not None and page_no not in page_numbers:
                continue
            try:
                page = pdf.load_page(index)
                native = normalize_text(page.get_text("text", sort=True))
                native_score = assess_text_quality(native)
                if is_acceptable_native_text(native, native_score):
                    yield PageResult(page_no, native, "native_text", native_score, None, "native_text_ok")
                    continue
                if not use_ocr:
                    yield PageResult(page_no, native, "native_text", native_score, None, "ocr_required", "OCR отключён")
                    continue
                if ocr_error:
                    yield PageResult(page_no, native, "native_text", native_score, None, "ocr_required", ocr_error)
                    continue

                pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
                ocr_text, confidence = _ocr_pixmap(pixmap, languages)
                quality = assess_text_quality(ocr_text)
                combined_quality = min(1.0, 0.75 * quality + 0.25 * confidence)
                if len(ocr_text) >= 20 and combined_quality >= 0.45:
                    yield PageResult(page_no, ocr_text, "tesseract", combined_quality, confidence, "ocr_done_review")
                else:
                    fallback_text = ocr_text if quality >= native_score else native
                    method = "tesseract" if fallback_text == ocr_text else "native_text"
                    yield PageResult(page_no, fallback_text, method, combined_quality, confidence, "low_quality", "Распознанный текст требует визуальной проверки")
            except Exception as exc:  # one broken page must not abort the document
                yield PageResult(page_no, "", "error", 0.0, None, "failed", str(exc))


def extract_pdf(path: Path, *, use_ocr: bool = True, ocr_lang: str = "rus+eng", dpi: int = 220) -> list[PageResult]:
    """Convenience wrapper used by tests and small documents; large ingestion is streamed."""
    return list(iter_pdf_pages(path, use_ocr=use_ocr, ocr_lang=ocr_lang, dpi=dpi))


def extract_text_file(path: Path) -> PageResult:
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".md" and raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            raw = parts[2].lstrip()
    if suffix in {".html", ".htm"}:
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(raw, "html.parser")
            for node in soup(["script", "style", "noscript"]):
                node.decompose()
            raw = soup.get_text("\n", strip=True)
        except ImportError:
            raw = re.sub(r"<[^>]+>", " ", raw)
    text = normalize_text(raw)
    score = assess_text_quality(text)
    status = "native_text_ok" if text else "low_quality"
    return PageResult(1, text, "native_text", score, None, status, "" if text else "Пустой текстовый файл")


def chunk_text(text: str, max_chars: int = 1100, overlap: int = 160) -> list[str]:
    if max_chars < 100 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Требуются max_chars >= 100 и 0 <= overlap < max_chars")
    text = normalize_text(text)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            candidates = [text.rfind(mark, start + int(max_chars * 0.65), end) for mark in ("\n", ". ", " ")]
            boundary = max(candidates)
            if boundary > start:
                end = boundary + (1 if text[boundary] == " " else 0)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _source_metadata(path: Path) -> tuple[str, str]:
    title = path.stem
    source_url = ""
    if path.suffix.lower() == ".md":
        raw = path.read_text(encoding="utf-8", errors="replace")
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) == 3:
                meta = parts[1]
                title_match = re.search(r"(?m)^title:\s*['\"]?(.*?)['\"]?\s*$", meta)
                url_match = re.search(r"(?m)^source_url:\s*['\"]?(https?://\S+)['\"]?\s*$", meta)
                if title_match:
                    title = title_match.group(1).strip()
                if url_match:
                    source_url = url_match.group(1).strip().rstrip("'\"")
    sidecar = path.with_suffix(path.suffix + ".url")
    if not source_url and sidecar.is_file():
        candidate = sidecar.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if candidate and candidate[0].startswith(("https://", "http://")):
            source_url = candidate[0].strip()
    return title, source_url


def _load_embedding_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Для векторного индекса установите sentence-transformers; без него доступен FTS5") from exc
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = min(int(getattr(model, "max_seq_length", 512)), 512)
    return model


def _store_page(conn: Any, document_id: str, corpus_id: str, page: PageResult, model: Any | None) -> int:
    chunks = chunk_text(page.text)
    vectors = None
    if model is not None and chunks:
        raw_vectors = model.encode(
            chunks, batch_size=min(4, len(chunks)), normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        import numpy as np
        vectors = [np.asarray(vector, dtype=np.float32) for vector in raw_vectors]

    with conn:
        old_ids = [row[0] for row in conn.execute(
            "SELECT chunk_id FROM chunks WHERE document_id=? AND page_start=?",
            (document_id, page.page_no),
        ).fetchall()]
        if old_ids:
            conn.executemany("DELETE FROM chunk_fts WHERE chunk_id=?", [(chunk_id,) for chunk_id in old_ids])
            conn.execute("DELETE FROM chunks WHERE document_id=? AND page_start=?", (document_id, page.page_no))
        conn.execute(
            """INSERT INTO pages(document_id,page_no,text,extraction_method,quality_score,ocr_confidence,status,error_message)
               VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(document_id,page_no) DO UPDATE SET
                 text=excluded.text, extraction_method=excluded.extraction_method,
                 quality_score=excluded.quality_score, ocr_confidence=excluded.ocr_confidence,
                 status=excluded.status, error_message=excluded.error_message,
                 processed_at=CURRENT_TIMESTAMP""",
            (document_id, page.page_no, page.text, page.extraction_method, page.quality_score,
             page.ocr_confidence, page.status, page.error_message),
        )
        for chunk_no, content in enumerate(chunks):
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{page.page_no}:{chunk_no}"))
            vector = vectors[chunk_no] if vectors is not None else None
            conn.execute(
                """INSERT INTO chunks(chunk_id,document_id,corpus_id,page_start,page_end,chunk_no,content,
                       extraction_method,page_status,quality_score,embedding,embedding_dim)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (chunk_id, document_id, corpus_id, page.page_no, page.page_no, chunk_no, content,
                 page.extraction_method, page.status, page.quality_score,
                 vector.tobytes() if vector is not None else None,
                 int(vector.size) if vector is not None else None),
            )
            conn.execute("INSERT INTO chunk_fts(chunk_id,corpus_id,content) VALUES(?,?,?)", (chunk_id, corpus_id, content))
    return len(chunks)


def _status_counts(conn: Any, document_id: str) -> dict[str, int]:
    rows = conn.execute(
        "SELECT status,COUNT(*) AS n FROM pages WHERE document_id=? GROUP BY status ORDER BY status",
        (document_id,),
    ).fetchall()
    return {row["status"]: int(row["n"]) for row in rows}


def ingest_file(
    path: Path, *, db_path: Path, corpus_id: str, root_dir: Path,
    use_ocr: bool = True, ocr_lang: str = "rus+eng", dpi: int = 220,
    force: bool = False, model: Any | None = None,
    progress_cb: Callable[[PageResult, int, int], None] | None = None,
) -> dict[str, Any]:
    """Ingest one file, committing every page so interrupted PDFs resume safely."""
    path = path.resolve()
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Неподдерживаемый тип файла: {path.suffix}")
    relative = str(path.relative_to(root_dir.resolve()))
    file_hash = sha256_file(path)
    page_count = pdf_page_count(path) if path.suffix.lower() == ".pdf" else 1
    title, source_url = _source_metadata(path)
    document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{corpus_id}:{relative}"))

    conn = connect_db(db_path)
    try:
        corpus_ids = {row[0] for row in conn.execute("SELECT DISTINCT corpus_id FROM documents").fetchall()}
        if corpus_ids and corpus_ids != {corpus_id}:
            raise ValueError(f"SQLite-файл уже привязан к другому корпусу: {sorted(corpus_ids)}. Создайте отдельную БД для {corpus_id}.")
        existing = conn.execute(
            "SELECT document_id,sha256,page_count FROM documents WHERE corpus_id=? AND source_path=?",
            (corpus_id, relative),
        ).fetchone()
        same_source = existing is not None and existing["sha256"] == file_hash
        if not existing:
            duplicate = conn.execute(
                "SELECT source_path FROM documents WHERE corpus_id=? AND sha256=? LIMIT 1",
                (corpus_id, file_hash),
            ).fetchone()
            if duplicate:
                return {"source": relative, "status": "duplicate", "duplicate_of": duplicate["source_path"], "sha256": file_hash}

        with conn:
            conn.execute("DELETE FROM ingestion_errors WHERE corpus_id=? AND source_path=?", (corpus_id, relative))
            if existing and not same_source:
                old_ids = [row[0] for row in conn.execute("SELECT chunk_id FROM chunks WHERE document_id=?", (document_id,)).fetchall()]
                if old_ids:
                    conn.executemany("DELETE FROM chunk_fts WHERE chunk_id=?", [(chunk_id,) for chunk_id in old_ids])
                conn.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
            conn.execute(
                """INSERT INTO documents(document_id,corpus_id,source_path,filename,title,source_url,sha256,file_type,page_count)
                   VALUES(?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(document_id) DO UPDATE SET
                     filename=excluded.filename,title=excluded.title,source_url=excluded.source_url,
                     sha256=excluded.sha256,file_type=excluded.file_type,page_count=excluded.page_count""",
                (document_id, corpus_id, relative, path.name, title, source_url, file_hash,
                 path.suffix.lower().lstrip("."), page_count),
            )
            if force:
                old_ids = [row[0] for row in conn.execute("SELECT chunk_id FROM chunks WHERE document_id=?", (document_id,)).fetchall()]
                if old_ids:
                    conn.executemany("DELETE FROM chunk_fts WHERE chunk_id=?", [(chunk_id,) for chunk_id in old_ids])
                conn.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
                conn.execute("DELETE FROM pages WHERE document_id=?", (document_id,))

        prior = conn.execute(
            "SELECT page_no,status,extraction_method,quality_score,ocr_confidence FROM pages WHERE document_id=?",
            (document_id,),
        ).fetchall()
        prior_by_page = {int(row["page_no"]): row for row in prior}
        if force:
            to_process = set(range(1, page_count + 1))
        else:
            to_process = {
                page_no for page_no in range(1, page_count + 1)
                if page_no not in prior_by_page or prior_by_page[page_no]["status"] in RETRY_PAGE_STATUSES
            }
        if path.suffix.lower() != ".pdf":
            page_iter = iter([extract_text_file(path)]) if 1 in to_process else iter([])
        else:
            page_iter = iter_pdf_pages(path, page_numbers=to_process, use_ocr=use_ocr, ocr_lang=ocr_lang, dpi=dpi)

        chunks_this_run = 0
        processed_this_run = 0
        next_result = iter(page_iter)
        for page_no in range(1, page_count + 1):
            if page_no not in to_process:
                row = prior_by_page[page_no]
                page_result = PageResult(
                    page_no, "", "skipped", float(row["quality_score"]), row["ocr_confidence"], str(row["status"])
                )
                if progress_cb is not None:
                    progress_cb(page_result, page_no, page_count)
                continue
            page_result = next(next_result)
            chunks_this_run += _store_page(conn, document_id, corpus_id, page_result, model)
            processed_this_run += 1
            if progress_cb is not None:
                progress_cb(page_result, page_no, page_count)

        present_rows = conn.execute(
            "SELECT page_no FROM pages WHERE document_id=? ORDER BY page_no", (document_id,)
        ).fetchall()
        present = {int(row["page_no"]) for row in present_rows}
        missing_pages = [page for page in range(1, page_count + 1) if page not in present]
        status = "indexed" if not same_source else ("resumed" if processed_this_run else "unchanged")
        return {
            "source": relative, "status": status, "pages": page_count,
            "processed_this_run": processed_this_run, "missing_pages": missing_pages,
            "page_statuses": _status_counts(conn, document_id),
            "chunks_this_run": chunks_this_run, "sha256": file_hash,
            "document_id": document_id,
        }
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Папка с оригинальными документами")
    parser.add_argument("--db", type=Path, required=True, help="SQLite-файл только для одного корпуса")
    parser.add_argument("--corpus", required=True, help="Идентификатор корпуса, например law или case-01")
    parser.add_argument("--ocr-lang", default="rus+eng")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--no-ocr", action="store_true", help="Только извлечение текстового слоя; страницы получат статус ocr_required")
    parser.add_argument("--force", action="store_true", help="Принудительно перестроить все страницы")
    parser.add_argument("--embedding-model", default="", help="Необязательная локальная модель sentence-transformers")
    args = parser.parse_args(argv)

    root = args.input.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Каталог не существует: {root}")
    if args.dpi < 100 or args.dpi > 600:
        parser.error("DPI должен быть в диапазоне 100..600")

    model = _load_embedding_model(args.embedding_model) if args.embedding_model else None
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        print(json.dumps({"error": "Документы не найдены", "input": str(root)}, ensure_ascii=False))
        return 2

    print(json.dumps({"event": "start", "files": len(files), "input": str(root), "corpus": args.corpus}, ensure_ascii=False), flush=True)
    summaries = []
    for index, path in enumerate(files, start=1):
        try:
            result = ingest_file(
                path, db_path=args.db.expanduser(), corpus_id=args.corpus, root_dir=root,
                use_ocr=not args.no_ocr, ocr_lang=args.ocr_lang, dpi=args.dpi,
                force=args.force, model=model,
                progress_cb=lambda page, current, total, filename=path.name: print(
                    json.dumps({
                        "event": "page", "file": filename, "current_page": current,
                        "total_pages": total, "page_no": page.page_no,
                        "status": page.status, "skipped": page.extraction_method == "skipped",
                    }, ensure_ascii=False), flush=True
                ),
            )
        except Exception as exc:  # persist document-level errors and continue to other files
            source = str(path.relative_to(root))
            failed_conn = connect_db(args.db.expanduser())
            try:
                corpus_ids = {row[0] for row in failed_conn.execute("SELECT DISTINCT corpus_id FROM documents").fetchall()}
                if not corpus_ids or corpus_ids == {args.corpus}:
                    failed_conn.execute(
                        "INSERT INTO ingestion_errors(corpus_id,source_path,error_message) VALUES(?,?,?)",
                        (args.corpus, source, str(exc)),
                    )
                    failed_conn.commit()
            finally:
                failed_conn.close()
            result = {"source": source, "status": "failed", "error": str(exc)}
        summaries.append(result)
        print(json.dumps({"event": "file", "current": index, "total": len(files), **result}, ensure_ascii=False), flush=True)

    conn = connect_db(args.db.expanduser())
    try:
        from .store import corpus_status
        status = corpus_status(conn, args.corpus)
        ingestion_errors = [dict(row) for row in conn.execute(
            "SELECT source_path,error_message,occurred_at FROM ingestion_errors WHERE corpus_id=? ORDER BY id DESC",
            (args.corpus,),
        ).fetchall()]
    finally:
        conn.close()
    failed = sum(1 for item in summaries if item["status"] == "failed")
    report = {
        "event": "complete", "summary": status, "files_processed": len(summaries),
        "files_failed": failed, "ingestion_errors": ingestion_errors, "items": summaries,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
