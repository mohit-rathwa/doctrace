# Known Limitations & Failure Cases

DocTrace is honest about what it can and cannot guarantee.

## Technical Constraints

1. **Retrieval ceiling**: If the relevant page is never retrieved (even after the single bounded recovery expansion), the reasoning model cannot answer correctly. `evaluation/run_eval.py` reports `retrieval_recall` separately from `answer_accuracy` so retrieval misses are visible rather than hidden.
2. **Model-assisted claim verification (Check 7) is imperfect**: Programmatic Checks 1–6 reliably catch nonexistent evidence IDs, cross-document leakage, wrong page numbers, mismatched quotes, missing image inputs, and unverified native-text operands. However, Check 7 (whether a nuanced natural-language claim follows faithfully from evidence) relies on a Gemini call and can still produce occasional false positives or false negatives.
3. **Visual chart operands cannot be text-verified programmatically**: When a calculation reads numbers solely from a raster chart bar or curve (not present in native text or table cells), Check 5 verifies that the actual page image was supplied to the model, rather than programmatically asserting the bar pixel value.
4. **Heuristic layout & cross-page table merging**:
   - Column detection handles clean 2- and 3-column academic/corporate layouts with vertical gutters. Highly irregular magazine grids, rotated text, or overlapping callout boxes lower `layout_confidence` and trigger full-page image fallback rather than claiming universal layout reconstruction.
   - Cross-page table merging matches consecutive pages with equal column counts, header similarity, or `"continued"` captions. Multi-table splits with changing column counts or intervening narrative pages require visual inspection.
5. **No Tesseract installed on default Windows dev machine**: On hosts without the Tesseract binary, scanned PDFs route through Gemini Vision OCR fallback (if `GEMINI_API_KEY` is set) or remain in `PARTIAL` status with rendered page images preserved for multimodal reasoning. The `Dockerfile` bundles `tesseract-ocr` for reproducible Linux deployments.
6. **Live benchmark not yet executed without API key**: All unit, ingestion, layout, table-merging, retrieval recall, and mocked end-to-end API tests pass offline. Executing `python -m evaluation.run_eval` against Gemini (comparing Baseline A Direct PDF, Baseline B Text RAG, and DocTrace) requires supplying a real `GEMINI_API_KEY` in `.env`. No benchmark accuracy/latency/cost numbers are reported until actually executed.
7. **Synchronous ingestion on upload**: `POST /api/v1/documents` currently ingests inline inside the request lifecycle. Very large scanned documents near the 200-page limit would benefit from background job queuing.
8. **Approximate cost estimates**: Token cost figures in telemetry and `evaluation/results.json` use configurable per-1M-token rates (`PRICE_INPUT_PER_1M`, `PRICE_OUTPUT_PER_1M`, `PRICE_EMBEDDING_PER_1M`) and should be treated as directional estimates, not billing invoices.

## Security Scope

- Designed for local or trusted single-instance evaluation.
- `X-Session-Id` isolates documents per session header, but does not provide cryptographic user authentication.
- Prompt injection mitigation wraps document content in `<UNTRUSTED_DOCUMENT_EVIDENCE>` delimiters with explicit system directives; however, no LLM defense against adversarial prompt injection inside images or text is 100% immune.
- Structured JSON logs redact raw document content, prompts, and API keys.
