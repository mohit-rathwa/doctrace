"""Three comparative architectures evaluated on identical documents, questions, and Gemini model:

- Baseline A (direct_pdf): Sends raw PDF bytes directly to Gemini without retrieval or verification.
- Baseline B (text_rag):   Native text extraction + BM25 chunks + text-only Gemini (no OCR, no tables, no visuals, no calculator, no validator).
- Proposed   (doctrace):   Full evidence-first multimodal pipeline (plus optional ablation switches).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal, Optional

import pymupdf
from pydantic import BaseModel

from app.config import Settings
from app.reasoning.gemini_client import GeminiClient
from app.retrieval.index import BM25Index
from app.schemas import AskRequest, AskResponse


class BaselineAnswerSchema(BaseModel):
    evidence_status: Literal["sufficient", "insufficient", "ambiguous"]
    answer: str = ""
    source_pages: list[int] = []
    evidence_quote: str = ""
    reason: str = ""


class BaselineResult(BaseModel):
    system: str
    answer: Optional[str]
    evidence_status: str
    source_pages: list[int]
    pages_retrieved: list[int]
    evidence_quote: str = ""
    reason: str = ""
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    error: Optional[str] = None


_DIRECT_SYS = (
    "Answer the question strictly using the attached PDF document. "
    "Cite the supporting 1-based page numbers in source_pages and include a short evidence_quote. "
    "If the answer cannot be determined from the PDF, return evidence_status='insufficient' and empty answer. "
    "If the question is genuinely ambiguous with multiple distinct interpretations, return evidence_status='ambiguous'."
)

_RAG_SYS = (
    "Answer the question strictly using the retrieved native text excerpts below. "
    "Cite supporting 1-based page numbers in source_pages and include a short evidence_quote. "
    "If the excerpts do not contain enough information, return evidence_status='insufficient' and empty answer. "
    "If the question is genuinely ambiguous, return evidence_status='ambiguous'."
)


def run_baseline_direct_pdf(
    pdf_path: Path,
    question: str,
    settings: Settings,
    gemini_client: GeminiClient,
) -> BaselineResult:
    t0 = time.perf_counter()
    pdf_bytes = pdf_path.read_bytes()
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    all_pages = list(range(1, doc.page_count + 1))
    doc.close()

    call = gemini_client.answer_direct_pdf(
        pdf_bytes=pdf_bytes,
        question=question,
        schema=BaselineAnswerSchema,
        system_instruction=_DIRECT_SYS,
    )
    parsed: BaselineAnswerSchema = call.parsed
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ans = parsed.answer.strip() if parsed.evidence_status == "sufficient" else None
    return BaselineResult(
        system="direct_pdf",
        answer=ans,
        evidence_status=parsed.evidence_status,
        source_pages=sorted(set(parsed.source_pages)) if parsed.evidence_status == "sufficient" else [],
        pages_retrieved=all_pages,
        evidence_quote=parsed.evidence_quote,
        reason=parsed.reason,
        latency_ms=latency_ms,
        input_tokens=call.input_tokens,
        output_tokens=call.output_tokens,
        estimated_cost_usd=settings.estimate_cost_usd(call.input_tokens, call.output_tokens),
    )


def build_text_rag_chunks(pdf_path: Path) -> list[tuple[str, int, str]]:
    """Naive text-only extraction (no OCR, no table parsing, no visuals) for Baseline B."""
    doc = pymupdf.open(str(pdf_path))
    chunks: list[tuple[str, int, str]] = []
    try:
        for i in range(doc.page_count):
            text = (doc[i].get_text("text") or "").strip()
            if not text:
                continue
            # Fixed ~800-char chunking with 120-char overlap (typical naive RAG)
            step = 680
            for idx, start in enumerate(range(0, len(text), step), start=1):
                piece = text[start : start + 800].strip()
                if piece:
                    chunks.append((f"p{i+1}-chunk-{idx}", i + 1, piece))
    finally:
        doc.close()
    return chunks


def run_baseline_text_rag(
    chunks: list[tuple[str, int, str]],
    question: str,
    settings: Settings,
    gemini_client: GeminiClient,
    top_k_chunks: int = 5,
) -> BaselineResult:
    t0 = time.perf_counter()
    if not chunks:
        return BaselineResult(
            system="text_rag",
            answer=None,
            evidence_status="insufficient",
            source_pages=[],
            pages_retrieved=[],
            reason="No native text could be extracted from the PDF.",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
        )

    ids = [c[0] for c in chunks]
    texts = [c[2] for c in chunks]
    page_map = {c[0]: c[1] for c in chunks}
    text_map = {c[0]: c[2] for c in chunks}

    bm25 = BM25Index(ids, texts)
    hits = bm25.score(question)[:top_k_chunks]
    if not hits:
        hits = [(cid, 0.0) for cid in ids[:top_k_chunks]]

    retrieved_pages = sorted({page_map[cid] for cid, _ in hits})
    context = "\n\n".join(
        f"[chunk={cid} | page={page_map[cid]}]\n{text_map[cid]}" for cid, _ in hits
    )
    prompt = f"QUESTION: {question}\n\nRETRIEVED_TEXT:\n{context}"

    call = gemini_client._call_structured(
        contents=[prompt],
        schema=BaselineAnswerSchema,
        system_instruction=_RAG_SYS,
        temperature=0.0,
        max_output_tokens=1536,
    )
    parsed: BaselineAnswerSchema = call.parsed
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ans = parsed.answer.strip() if parsed.evidence_status == "sufficient" else None
    return BaselineResult(
        system="text_rag",
        answer=ans,
        evidence_status=parsed.evidence_status,
        source_pages=sorted(set(parsed.source_pages)) if parsed.evidence_status == "sufficient" else [],
        pages_retrieved=retrieved_pages,
        evidence_quote=parsed.evidence_quote,
        reason=parsed.reason,
        latency_ms=latency_ms,
        input_tokens=call.input_tokens,
        output_tokens=call.output_tokens,
        estimated_cost_usd=settings.estimate_cost_usd(call.input_tokens, call.output_tokens),
    )


def doctrace_response_to_result(system_label: str, resp: AskResponse) -> BaselineResult:
    quote = "; ".join((c.quote or c.description or c.evidence_id) for c in resp.evidence[:3])
    return BaselineResult(
        system=system_label,
        answer=resp.answer,
        evidence_status=resp.evidence_status.value,
        source_pages=resp.source_pages,
        pages_retrieved=resp.telemetry.pages_retrieved,
        evidence_quote=quote,
        reason=resp.reason or "",
        latency_ms=resp.telemetry.latency_ms,
        input_tokens=resp.telemetry.input_tokens,
        output_tokens=resp.telemetry.output_tokens,
        estimated_cost_usd=resp.telemetry.estimated_cost_usd,
    )
