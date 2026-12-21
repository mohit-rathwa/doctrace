# Engineering Trade-offs

Every technical choice in DocTrace prioritizes accuracy, multimodal grounding, traceability, and reliability under an 8–12 hour single-instance assignment scope.

## Selected Stack vs Alternatives

| Component | Choice | Alternative Considered | Rationale |
| --- | --- | --- | --- |
| API Layer | FastAPI + Pydantic v2 | Flask / Django | Typed contracts, automatic OpenAPI docs at `/docs`, fast request validation. |
| PDF Engine | PyMuPDF (`fitz`) | pdfplumber / unstructured / cloud parser | Fast local rendering, spatial text dicts, `find_tables()`, image & vector drawing inspection in one package with no cloud lock-in during ingestion. |
| OCR | Tesseract → optional EasyOCR → Gemini Vision OCR | Sending every page to Gemini OCR | Avoids unnecessary API cost and latency on native-text PDFs while still handling scanned pages reliably even on machines without Tesseract installed. |
| Retrieval | Pure-Python BM25 + optional Gemini embeddings (RRF) | Dedicated vector DB (Pinecone/Qdrant/Chroma) | Zero extra infrastructure for small document corpora; BM25 excels on exact codes, table headers, years, and numeric identifiers (`H-400`, `Q4`, `MRR@10`). |
| Orchestration | Custom typed Python pipeline | LangChain / multi-agent graph | Transparent control flow, fewer hidden prompts, strict verification gates, easier debugging and offline unit testing. |
| Numerical Math | Python `Decimal` whitelist | LLM mental arithmetic / `eval()` | Eliminates floating-point drift and arbitrary code execution risk; keeps source operands linked to evidence IDs. |
| Persistence | SQLite (WAL) + local filesystem | PostgreSQL + S3 + Redis/Celery | Minimal operational footprint for a single-instance deployment while preserving document state, page failures, evidence records, and telemetry persistently. |
| Frontend | Single-file vanilla HTML/JS workbench | React/Next.js SPA | Keeps focus on the 80% backend/grounding evaluation weight while still giving reviewers click-to-highlight source inspection. |

## Deliberately Deferred for Production Scale

When evolving DocTrace from a single-instance engine to a multi-tenant production service, the natural upgrades are:
1. **Durable async ingestion queue** (e.g., Celery/Temporal/Cloud Tasks) so `POST /documents` returns `202 Accepted` immediately for 200-page scanned PDFs.
2. **Object storage + PostgreSQL + pgvector** for horizontal scaling, concurrent writes, and lifecycle retention policies.
3. **Authentication & tenant isolation** replacing the lightweight `X-Session-Id` header scope.
4. **Sandboxed PDF parser workers** (seccomp/container isolation) to harden parsing of untrusted external PDFs.
5. **Multimodal page embeddings** (e.g., ColPali/SigLIP-style) so visually rich pages without captions or OCR labels are retrieved semantically without ingestion-time LLM descriptions.
