"""Unit/component tests covering PDF validation, ingestion modalities, and hybrid retrieval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.pdf_parser import PdfValidationError, validate_pdf_bytes
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.index import BM25Index, reciprocal_rank_fusion, tokenize
from app.retrieval.retriever import HybridRetriever
from app.schemas import DocumentStatus, EvidenceType
from app.storage.artifacts import ArtifactStore
from app.storage.database import Database

DOCS_DIR = Path(__file__).resolve().parent.parent.parent / "evaluation" / "documents"
QUESTIONS_PATH = Path(__file__).resolve().parent.parent.parent / "evaluation" / "questions.json"


def test_pdf_validation_rejects_bad_inputs() -> None:
    with pytest.raises(PdfValidationError) as e1:
        validate_pdf_bytes(b"", "empty.pdf", 1024 * 1024, 10)
    assert e1.value.error_code == "EMPTY_FILE"

    with pytest.raises(PdfValidationError) as e2:
        validate_pdf_bytes(b"not a pdf at all", "fake.pdf", 1024 * 1024, 10)
    assert e2.value.error_code == "INVALID_PDF"

    with pytest.raises(PdfValidationError) as e3:
        validate_pdf_bytes(b"%PDF-1.4\ncorruptgarbage", "bad.pdf", 1024 * 1024, 10)
    assert e3.value.error_code == "CORRUPT_PDF"

    fin_bytes = (DOCS_DIR / "financial_report.pdf").read_bytes()
    with pytest.raises(PdfValidationError) as e4:
        validate_pdf_bytes(fin_bytes, "big.pdf", 100, 10)
    assert e4.value.error_code == "FILE_TOO_LARGE"

    with pytest.raises(PdfValidationError) as e5:
        validate_pdf_bytes(fin_bytes, "many.pdf", 10 * 1024 * 1024, 2)
    assert e5.value.error_code == "TOO_MANY_PAGES"


def test_tokenizer_and_rrf() -> None:
    toks = tokenize("Helios H-400 retains 94.2% at MRR@10")
    assert "h-400" in toks
    assert "400" in toks
    assert "94.2%" in toks
    bm25 = BM25Index(["d1", "d2"], ["Helios H-400 grid inverter", "Annual revenue report"])
    hits = bm25.score("H-400 inverter")
    assert hits[0][0] == "d1"

    fused = reciprocal_rank_fusion([[("a", 1.0), ("b", 0.5)], [("b", 0.9), ("c", 0.1)]])
    assert fused["b"] > fused["a"] > fused["c"]


def test_real_benchmark_pdfs_ingest_and_retrieve(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path,
        enable_visual_descriptions=False,
        enable_gemini_ocr_fallback=False,
    )
    db = Database(cfg.db_path)
    art = ArtifactStore(cfg.artifacts_dir)
    pipe = IngestionPipeline(cfg, db, art)
    ret = HybridRetriever(cfg, db)

    try:
        doc_ids: dict[str, str] = {}
        for name in ("financial_report.pdf", "research_paper.pdf", "scanned_memo.pdf", "heldout_manual.pdf"):
            pdf_bytes = (DOCS_DIR / name).read_bytes()
            did = "doc_" + name.replace(".pdf", "")
            db.create_document(did, "s", name, hashlib.sha256(pdf_bytes).hexdigest(), len(pdf_bytes))
            art.save_pdf(did, pdf_bytes)
            status = pipe.ingest_document(did, pdf_bytes)
            doc_ids[name] = did
            if name == "scanned_memo.pdf":
                assert status == DocumentStatus.PARTIAL
            else:
                assert status == DocumentStatus.READY

        # Verify multi-column detection on truly two-column pages
        fin = db.get_document(doc_ids["financial_report.pdf"], "s")
        assert fin is not None
        assert fin.pages[1].is_multi_column is True
        assert fin.pages[1].column_count == 2
        assert fin.ingestion_metrics.merged_cross_page_tables == 1
        assert fin.ingestion_metrics.visual_regions_detected >= 2

        res = db.get_document(doc_ids["research_paper.pdf"], "s")
        assert res is not None
        assert res.pages[0].is_multi_column is True
        assert res.ingestion_metrics.visual_regions_detected >= 2

        man = db.get_document(doc_ids["heldout_manual.pdf"], "s")
        assert man is not None
        assert man.pages[1].is_multi_column is True
        assert man.ingestion_metrics.merged_cross_page_tables == 1

        # Verify merged header paths exist cleanly
        fin_ev = db.get_document_evidence(doc_ids["financial_report.pdf"])
        p3_sum = next(e for e in fin_ev if e.evidence_id == "p3-table1-summary")
        assert "Domestic > Revenue" in p3_sum.context["headers"]
        assert "International > Units" in p3_sum.context["headers"]

        # Verify scanned memo pages are detected as scanned with zero native chars
        scan = db.get_document(doc_ids["scanned_memo.pdf"], "s")
        assert scan is not None
        assert all(p.is_scanned and p.native_char_count == 0 for p in scan.pages)

        # Verify retrieval recall over all 22 answerable benchmark questions
        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        hits, total = 0, 0
        for q in questions:
            exp = set(q["expected_pages"])
            if not exp:
                continue
            total += 1
            bundle = ret.retrieve(doc_ids[q["document"]], q["question"])
            if exp.issubset(set(bundle.selected_pages)):
                hits += 1
        assert total == 22
        assert hits == 22
    finally:
        db.close()
