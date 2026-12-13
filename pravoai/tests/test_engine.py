from __future__ import annotations

import sqlite3
from pathlib import Path

import fitz

from pravoai.engine.ingest import assess_text_quality, extract_pdf, ingest_file
from pravoai.engine.retrieval import lexical_search, reciprocal_rank_fusion, search
from pravoai.engine.store import connect_db, connect_db_readonly, corpus_status


def test_text_quality_rejects_empty_and_garbage():
    assert assess_text_quality("") == 0
    assert assess_text_quality("\\\\\\\\ !!! ////") < 0.6
    assert assess_text_quality("Договор заключён между сторонами. Срок оплаты составляет десять дней.") > 0.5


def test_rrf_merges_ranks_without_duplicate_chunks():
    lexical = [{"chunk_id": "a", "content": "one"}, {"chunk_id": "b", "content": "two"}]
    vector = [{"chunk_id": "b", "content": "two"}, {"chunk_id": "c", "content": "three"}]
    fused = reciprocal_rank_fusion(lexical, vector)
    assert [item["chunk_id"] for item in fused] == ["b", "a", "c"]
    assert len({item["chunk_id"] for item in fused}) == 3


def test_page_index_and_fts_citation(tmp_path: Path):
    source_dir = tmp_path / "incoming"
    source_dir.mkdir()
    pdf_path = source_dir / "legal-note.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Article 159 of the Criminal Code establishes liability for fraud in these documented circumstances.", fontsize=12)
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    db_path = tmp_path / "case.sqlite3"
    result = ingest_file(pdf_path, db_path=db_path, corpus_id="case-demo", root_dir=source_dir, use_ocr=False)
    assert result["pages"] == 2

    conn = connect_db(db_path)
    try:
        rows = conn.execute("SELECT page_no,status FROM pages ORDER BY page_no").fetchall()
        assert [row["page_no"] for row in rows] == [1, 2]
        assert rows[0]["status"] == "native_text_ok"
        assert rows[1]["status"] == "ocr_required"
        hits = lexical_search(conn, "159 мошенничестве", "case-demo")
        assert hits
        assert hits[0]["page_start"] == 1
        status = corpus_status(conn, "case-demo")
        assert status["pages"]["native_text_ok"] == 1
        assert status["pages"]["ocr_required"] == 1
    finally:
        conn.close()


def test_corpus_filter_is_enforced(tmp_path: Path):
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    txt = source_dir / "law.md"
    txt.write_text("# УК РФ\n\nСтатья 159. Мошенничество. Текст нормы для проверки поиска.", encoding="utf-8")
    db_path = tmp_path / "separate.sqlite3"
    ingest_file(txt, db_path=db_path, corpus_id="law", root_dir=source_dir, use_ocr=False)
    conn = connect_db(db_path)
    try:
        assert search(conn, "159 мошенничество", "law")
        assert search(conn, "159 мошенничество", "another-case") == []
    finally:
        conn.close()


def test_ocr_extracts_image_only_pdf_page(tmp_path: Path):
    import io
    import importlib.util
    import pytest

    if importlib.util.find_spec("pytesseract") is None or importlib.util.find_spec("PIL") is None:
        pytest.skip("OCR optional dependencies are not installed")
    from PIL import Image, ImageDraw
    import pytesseract
    if "eng" not in pytesseract.get_languages(config=""):
        pytest.skip("Tesseract eng language data is not installed")

    image = Image.new("RGB", (1400, 600), "white")
    ImageDraw.Draw(image).text((80, 100), "Evidence page number 42 says payment was made.", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    pdf = fitz.open()
    page = pdf.new_page(width=600, height=300)
    page.insert_image(page.rect, stream=buffer.getvalue())
    source = tmp_path / "scanned.pdf"
    pdf.save(source)
    pdf.close()

    pages = extract_pdf(source, use_ocr=True, ocr_lang="eng", dpi=180)
    assert len(pages) == 1
    assert pages[0].status == "ocr_done_review"
    assert "Evidence" in pages[0].text
    assert pages[0].page_no == 1


def test_read_only_mcp_facade_returns_page_citations(tmp_path: Path, monkeypatch):
    from pravoai.engine import mcp_server

    source_dir = tmp_path / "private-case"
    source_dir.mkdir()
    source = source_dir / "statement.txt"
    source.write_text("Witness statement says the meeting took place on 12 May and records the payment date.", encoding="utf-8")
    db_path = tmp_path / "case-only.sqlite3"
    ingest_file(source, db_path=db_path, corpus_id="case-01", root_dir=source_dir, use_ocr=False)

    monkeypatch.setattr(mcp_server, "DB_PATH", db_path)
    monkeypatch.setattr(mcp_server, "CORPUS_ID", "case-01")
    monkeypatch.setattr(mcp_server, "EMBEDDING_MODEL", "")
    payload = __import__("json").loads(mcp_server.tool_search("witness payment", 5))
    assert payload["corpus_id"] == "case-01"
    assert payload["results"]
    assert payload["results"][0]["page_start"] == 1
    assert payload["results"][0]["filename"] == "statement.txt"
    status = __import__("json").loads(mcp_server.tool_status())
    assert status["pages"]["native_text_ok"] == 1


def test_database_rejects_mixing_corpus_ids(tmp_path: Path):
    import pytest

    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    a = source_dir / "a.txt"
    a.write_text("The document describes the legal position and evidence in detail.", encoding="utf-8")
    b = source_dir / "b.txt"
    b.write_text("The second document describes a separate matter and evidence in detail.", encoding="utf-8")
    db_path = tmp_path / "should-not-mix.sqlite3"
    ingest_file(a, db_path=db_path, corpus_id="law", root_dir=source_dir, use_ocr=False)
    with pytest.raises(ValueError, match="другому корпусу"):
        ingest_file(b, db_path=db_path, corpus_id="case-01", root_dir=source_dir, use_ocr=False)


def test_mcp_database_connection_is_read_only(tmp_path: Path):
    import pytest

    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    source = source_dir / "law.txt"
    source.write_text("The official source gives the applicable text and publication date for review.", encoding="utf-8")
    db_path = tmp_path / "law.sqlite3"
    ingest_file(source, db_path=db_path, corpus_id="law", root_dir=source_dir, use_ocr=False)

    conn = connect_db_readonly(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM documents")
    finally:
        conn.close()


def test_interrupted_pdf_ingestion_resumes_from_last_committed_page(tmp_path: Path):
    import pytest

    source_dir = tmp_path / "incoming"
    source_dir.mkdir()
    pdf_path = source_dir / "three-pages.pdf"
    pdf = fitz.open()
    for number in range(1, 4):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Page {number} contains a complete searchable legal record and source statement.", fontsize=12)
    pdf.save(pdf_path)
    pdf.close()
    db_path = tmp_path / "case.sqlite3"

    def stop_after_first_page(page, current, total):
        if current == 1:
            raise RuntimeError("simulated interruption after committed page one")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        ingest_file(pdf_path, db_path=db_path, corpus_id="case-01", root_dir=source_dir, use_ocr=False, progress_cb=stop_after_first_page)

    conn = connect_db(db_path)
    try:
        rows = conn.execute("SELECT page_no FROM pages ORDER BY page_no").fetchall()
        assert [row["page_no"] for row in rows] == [1]
        partial = corpus_status(conn, "case-01")
        assert partial["expected_pages"] == 3
        assert partial["accounted_pages"] == 1
        assert partial["unaccounted_pages"] == 2
    finally:
        conn.close()

    result = ingest_file(pdf_path, db_path=db_path, corpus_id="case-01", root_dir=source_dir, use_ocr=False)
    assert result["status"] == "resumed"
    assert result["processed_this_run"] == 2
    assert result["missing_pages"] == []
    assert result["page_statuses"]["native_text_ok"] == 3
