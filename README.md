# DocTrace — Evidence-First Multimodal Document Intelligence Engine

DocTrace is a production-minded PDF intelligence engine that combines coordinate-aware layout analysis, merged/cross-page table reconstruction, raster & vector visual detection, selective OCR routing, hybrid BM25 + optional embedding retrieval, deterministic Python `Decimal` math, programmatic citation validation, and honest abstention.

> **Evaluation status:** Offline unit tests, integration tests, real 4-PDF ingestion, and retrieval recall checks pass. Live LLM benchmark scores across Direct PDF, Text RAG, and DocTrace are **pending execution** with your `GEMINI_API_KEY` — no metrics are fabricated.

## Features

- **Unified Evidence Store**: Every text block, OCR line, table cell, table summary, cross-page merged table, visual region, and page anchor carries a stable `evidence_id`, page number, extraction method, authority flag, and normalized `[0..1]` bounding box in SQLite.
- **Modality-Aware Ingestion**:
  - Tables extracted before prose with merged horizontal headers (`Domestic > Revenue`) and cross-page continuation linking (`p4-p5-table-merged-1`).
  - Geometric 2- and 3-column layout reconstruction (handles spanning titles cleanly; flags ambiguous pages for visual inspection).
  - Visual region detection for both embedded raster images and vector chart/diagram clusters.
  - Selective OCR routing on scanned/text-sparse pages: Tesseract → optional EasyOCR → Gemini Vision OCR fallback.
- **Hybrid Retrieval & Cost-Aware Visual Escalation**:
  - Okapi BM25 + optional Gemini embeddings via Reciprocal Rank Fusion (RRF).
  - Automatically pulls linked cross-page table continuations.
  - Sends page images only for visual/scanned/low-confidence pages on pass 1, expanding up to `TOP_K_MAX_PAGES` with full visual fallback on at most one bounded recovery attempt.
- **Deterministic Numerical Reasoning**: Whitelisted operations (`sum`, `average`, `min`, `max`, `difference`, `ratio`, `percentage_change`, `comparison`, `product`) executed in Python `Decimal` with unit compatibility checks (never uses `eval()`).
- **7-Point Evidence Verification & Abstention**: Validates evidence ID existence, document ownership, page authenticity, quote fidelity, numerical operands, visual-image provision, and optional claim support; abstains cleanly (`insufficient` / `ambiguous`) when evidence fails verification.
- **Typed Error Handling & Observability**: Provider errors (`429`, `503`, `504`, `502`) are never disguised as insufficient evidence. Structured JSON logs track request IDs, latency, tokens, and approximate cost while redacting raw document content and secrets.
- **Interactive Evidence Workbench**: Lightweight dark-mode viewer at `/` displaying source pages with clickable normalized bounding-box overlays, calculation traces, verification badges, and telemetry.

## Quick Start (Windows PowerShell)

```powershell
# 1. Optional: create a virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configure your Gemini API key privately (never commit .env)
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 3. Generate the 4 reproducible benchmark PDFs (already included in evaluation/documents/)
python -m evaluation.generate_benchmark_pdfs

# 4. Run the offline automated test suite (requires zero API keys)
python -m pytest -v

# 5. Start the API server & evidence workbench
python -m uvicorn app.main:app --env-file .env --reload
```

Open:
- Evidence Workbench: `http://127.0.0.1:8000`
- Swagger OpenAPI Docs: `http://127.0.0.1:8000/docs`

> **Tesseract OCR (optional on Windows):** Install Tesseract (`C:\Program Files\Tesseract-OCR\tesseract.exe`) for offline scanned-page OCR with word/line bounding boxes. Without Tesseract, DocTrace automatically falls back to Gemini Vision OCR (when `GEMINI_API_KEY` is configured) or preserves scanned page images for multimodal reasoning.

## Docker

```bash
docker build -t doctrace .
docker run --rm -p 8000:8000 --env-file .env doctrace
```

The Docker image bundles `tesseract-ocr` for fully reproducible Linux OCR execution.

## REST API Overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service readiness, Gemini key status, OCR & SQLite checks |
| `GET` | `/api/v1/documents` | List documents in current `X-Session-Id` scope |
| `POST` | `/api/v1/documents` | Upload & ingest PDF (validated, SHA-256 deduplicated) |
| `GET` | `/api/v1/documents/{id}` | Processing status, page diagnostics & ingestion metrics |
| `POST` | `/api/v1/documents/{id}/ask` | Grounded multimodal QA with citations, math trace & telemetry |
| `GET` | `/api/v1/documents/{id}/pages/{n}` | Fetch rendered PNG page image |
| `GET` | `/api/v1/documents/{id}/evidence/{eid}` | Fetch canonical stored evidence record |
| `DELETE` | `/api/v1/documents/{id}` | Delete document metadata, evidence, embeddings & artifacts |

Optional header `X-Session-Id` isolates documents between sessions (defaults to `"default"` when `REQUIRE_SESSION_HEADER=false`).

## Reproducible 25-Question Evaluation Benchmark

Four structurally distinct PDFs (generated reproducibly via `evaluation/generate_benchmark_pdfs.py`):
1. `financial_report.pdf` (6p) — multi-column notes, merged-header revenue table, cross-page OpEx table (pp. 4–5), 2 raster charts.
2. `research_paper.pdf` (4p) — two-column paper, architecture diagram with feedback arrow, merged benchmark table, latency-vs-throughput plot.
3. `scanned_memo.pdf` (3p) — authentic skewed rasterized scan with **zero native text layer** (memo text, vendor table, incident bar chart).
4. `heldout_manual.pdf` (5p) — previously unseen hardware manual with two-column fault codes, wiring block diagram, cross-page maintenance table, derating curve.

Question breakdown (`evaluation/questions.json`, 25 total):
- Text & complex layouts: 4
- Tables & merged headers: 4
- Charts & graphs: 4
- Images & diagrams: 3
- Numerical reasoning: 3
- Cross-page reasoning: 4
- Unanswerable / ambiguous: 3

Run all three systems (identical Gemini model, PDFs, and questions):

```powershell
python -m evaluation.run_eval
```

Run with focused ablations:

```powershell
python -m evaluation.run_eval --systems direct_pdf text_rag doctrace doctrace_no_visual doctrace_no_validator doctrace_no_calc
```

Results (including per-question pass/fail, answer accuracy, evidence accuracy, retrieval recall, abstention precision, hallucination rate, numerical accuracy, P50/P95 latency, query cost, ingestion time, and amortized cost over 10 queries) are saved to `evaluation/results.json`.

## Documentation

- [Architecture & System Diagram](docs/architecture.md)
- [Design Trade-offs](docs/tradeoffs.md)
- [Known Limitations](docs/limitations.md)
