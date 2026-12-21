# DocTrace Architecture

DocTrace is an **evidence-first multimodal retrieval and reasoning engine**. Rather than collapsing every PDF into plain text chunks or blindly uploading entire documents on every query, it preserves layout, tables, visual regions, and page images under a single canonical evidence schema, verifies every claim against stored artifacts, computes numerical answers deterministically in Python, and abstains when evidence is insufficient.

## System Flow

```mermaid
flowchart TD
    A["PDF Upload (POST /api/v1/documents)"] --> B["Validation (Magic bytes, size, pages, encryption) + SHA-256 Dedup"]
    B --> C["Page Renderer (PNG ground truth)"]
    C --> D["Table Extractor (PyMuPDF find_tables + merged headers + cross-page merge)"]
    C --> E["Layout Extractor (Column detection + spanning bands + reading order)"]
    C --> F["Visual Detector (Raster images + vector chart/diagram clusters)"]
    E --> G{"Scanned / Text-Sparse?"}
    G -->|Yes| H["Selective OCR (Tesseract -> optional EasyOCR -> Gemini Vision OCR)"]
    G -->|No| I["Unified Evidence Store (SQLite + Local Artifacts)"]
    H --> I
    D --> I
    F --> J["Optional Bounded Visual Descriptions (search_aid_only=true)"]
    J --> I

    Q["User Question (POST /api/v1/documents/{id}/ask)"] --> R["Hybrid Retriever (BM25 + optional Embeddings RRF + modality priors)"]
    I --> R
    R --> S["Adaptive Context Builder (Text/Tables + Targeted Page Images + Continuation Pages)"]
    S --> T["Gemini Structured Output (Untrusted-data framing)"]
    T --> U["Evidence Validator Checks 1-6"]
    T --> V["Deterministic Calculator (Python Decimal, no eval)"]
    V --> W["Check 7 Claim Support Audit (optional)"]
    U --> W
    W --> X{"Valid & Sufficient?"}
    X -->|No, 1st pass| Y["Bounded Recovery Expansion (more pages + page images)"]
    Y --> T
    X -->|Yes| Z["Grounded Answer + Source Pages + Highlightable BBoxes + Telemetry"]
    X -->|Still No| AB["Honest Abstention (insufficient / ambiguous)"]
```

## Core Architectural Decisions

### 1. Unified Evidence Representation (`app/schemas.py`)
Every extracted artifact receives a stable deterministic ID scoped to its document:
- Native text blocks: `p{page}-text-{idx}`
- OCR lines/blocks: `p{page}-ocr-{idx}`
- Table cells: `p{page}-table{t}-r{r}-c{c}` (carries `row_header`, `column_header`, `unit`, `table_title`)
- Table summaries: `p{page}-table{t}-summary` (Markdown + unit hint + continuation links)
- Cross-page merged tables: `p{start}-p{end}-table-merged-{idx}` (retains `source_evidence_ids`)
- Visual regions: `p{page}-visual-{idx}` (raster image or vector drawing cluster bbox)
- Full-page visual anchor: `p{page}-page-image` (used when exact visual crop cannot be isolated)
- Search-aid visual descriptions: `p{page}-vdesc-{idx}` (`is_authoritative=False` — cannot satisfy citations unless the actual page image was sent to the model)

All bounding boxes are normalized to `[0.0, 1.0]` relative to page width/height so the demo viewer highlights source regions faithfully at any display scale.

### 2. Modality-Aware Ingestion (`app/ingestion/`)
- **Table extraction runs before prose extraction** so table cell text is not duplicated inside prose blocks.
- **Multi-column detection (`layout.py`)** projects narrow blocks sharing a vertical band (excluding lone half-width headings that cross the center gutter) to identify 2- and 3-column layouts while keeping full-width spanning bands in reading order.
- **Merged-cell & cross-page tables (`table_extractor.py`)** forward-fill horizontal `colspan` headers (`Domestic > Revenue`) and vertical `rowspan` group labels, and link adjacent-page continuations when column count, header similarity, or `"continued"` captions match.
- **Selective OCR routing (`ocr.py`)** triggers only when native text falls below thresholds or a large image covers a text-sparse page. Routing order: Tesseract → optional EasyOCR → Gemini Vision OCR fallback → graceful `PARTIAL` status preserving the rendered page image.

### 3. Hybrid Retrieval (`app/retrieval/`)
- Pure-Python Okapi BM25 preserving alphanumeric identifiers (`H-400`, `Q4`), percentages, and hyphenated terms.
- Optional semantic embeddings fused via **Reciprocal Rank Fusion (RRF, k=60)**.
- Modality-aware structural priors boost table pages for tabular questions and visual/scanned pages for chart/diagram questions.
- **Cost-conscious image attachment**: attaches rendered page images *only* for pages containing visuals, scans, or low-confidence layouts on pass 1 (avoiding unnecessary vision tokens on prose-only pages), escalating to broader visual attachment only during the single bounded recovery pass.
- **Continuation expansion**: whenever one page of a cross-page table is retrieved, linked continuation pages are pulled automatically.

### 4. Verification, Deterministic Math & Abstention (`app/reasoning/`)
- **Deterministic calculator (`calculator.py`)** executes whitelisted operations (`sum`, `average`, `min`, `max`, `difference`, `ratio`, `percentage_change`, `comparison`, `product`) in Python `Decimal` with unit compatibility checks and scale conversions (`INR lakhs` ↔ `INR crores`, etc.). Never calls `eval()`.
- **Evidence validator (`evidence_validator.py`)** enforces:
  1. Cited `evidence_id` exists.
  2. Belongs to the requested `document_id`.
  3. Claimed `page` matches record metadata (allowing constituent pages for `MERGED_TABLE`).
  4. Quoted text matches stored content (exact normalized substring or token overlap score ≥ 0.70).
  5. Numerical operands appear inside their cited source records (or attached image for visual chart operands).
  6. Cited visual regions / page images / visual descriptions had the actual page image supplied to the model.
  7. Optional model-assisted claim-support audit (executed only after Checks 1–6 pass).
- **One bounded recovery attempt**: expands retrieval (`top_k_max_pages`) and attaches page images when pass 1 fails verification or requests visual inspection. If evidence remains invalid/insufficient, DocTrace abstains honestly.
- **Typed provider errors**: Gemini 429, 504, 503, and missing API key errors return real HTTP error codes and are **never** disguised as `"insufficient"` document evidence.

## Repository Structure

```
app/
  main.py                  # FastAPI entrypoint, middleware, error handlers, health check
  config.py                # Env-driven Settings & approximate token pricing
  schemas.py               # Unified evidence, API, and flat Gemini response schemas
  observability.py         # Structured JSON logging with secret/content redaction
  api/
    documents.py           # Upload, list, status, page PNG, evidence JSON, delete
    questions.py           # POST /ask with typed provider error mapping
  ingestion/
    pdf_parser.py          # Validation, PNG rendering, raster/vector visual detection
    layout.py              # Column detection & coordinate-aware reading order
    ocr.py                 # Scanned detection + Tesseract / EasyOCR / Gemini OCR routing
    table_extractor.py     # Merged headers/cells + cross-page table linking
    pipeline.py            # Ingestion orchestrator & per-page failure isolation
  retrieval/
    index.py               # Okapi BM25, cosine similarity, RRF fusion
    retriever.py           # Hybrid page ranking, continuation & bounded expansion
  reasoning/
    gemini_client.py       # google-genai SDK wrapper, retries, timeouts, token/cost tracking
    calculator.py          # Decimal math engine with unit validation
    evidence_validator.py  # Checks 1-6 + Check 7 hook
    answer_engine.py       # Adaptive multimodal routing, recovery, abstention
  storage/
    database.py            # Thread-safe SQLite store (WAL, cascading deletes)
    artifacts.py           # Safe UUID-validated artifact paths & image resizing
demo/
  index.html               # Lightweight evidence workbench with bbox highlighting
evaluation/
  generate_benchmark_pdfs.py  # Reproducible 4-PDF benchmark generator
  questions.json           # 25 diverse ground-truth questions across 7 categories
  baselines.py             # Baseline A (Direct PDF), Baseline B (Text RAG), DocTrace adapter
  run_eval.py              # Comparative evaluation & ablation runner
tests/
  unit/                    # Calculator, validator, ingestion & retrieval tests
  integration/             # Full API end-to-end tests with FakeGeminiClient
docs/
  architecture.md
  tradeoffs.md
  limitations.md
```
