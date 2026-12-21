"""REST endpoint for grounded multimodal question answering."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.documents import resolve_session_id
from app.observability import log_event, request_id_var
from app.reasoning.gemini_client import GeminiError
from app.schemas import AskRequest, AskResponse, DocumentStatus

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/documents", tags=["questions"])


@router.post("/{document_id}/ask", response_model=AskResponse)
async def ask_question(
    request: Request,
    document_id: str,
    payload: AskRequest,
    session_id: str = Depends(resolve_session_id),
) -> AskResponse:
    db = request.app.state.db
    engine = request.app.state.answer_engine
    req_id = request_id_var.get()

    row = db.get_document_row(document_id, session_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "DOCUMENT_NOT_FOUND", "message": "Document not found."},
        )

    doc_status = DocumentStatus(row["status"])
    if doc_status == DocumentStatus.FAILED:
        raise HTTPException(
            status_code=422,
            detail={
                "error_code": "DOCUMENT_FAILED",
                "message": "Document failed ingestion and cannot be queried.",
                "detail": row.get("error_message"),
            },
        )
    if doc_status in {DocumentStatus.UPLOADED, DocumentStatus.PROCESSING}:
        raise HTTPException(
            status_code=409,
            detail={
                "error_code": "DOCUMENT_PROCESSING",
                "message": "Document is still being processed. Try again shortly.",
            },
        )

    t0 = time.perf_counter()
    try:
        return engine.ask(
            document_id=document_id,
            doc_status=doc_status,
            page_count=row["page_count"],
            request=payload,
            request_id=req_id,
            session_id=session_id,
        )
    except GeminiError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        db.log_query(
            request_id=req_id,
            document_id=document_id,
            session_id=session_id,
            question=payload.question,
            evidence_status=None,
            reasoning_type=None,
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            recovery_attempted=False,
            error_code=exc.error_code,
        )
        log_event(
            logger,
            "question_provider_error",
            logging.ERROR,
            document_id=document_id,
            error_code=exc.error_code,
            status_code=exc.status_code,
            latency_ms=latency_ms,
        )
        # Never disguise API outages or missing credentials as insufficient document evidence!
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error_code": exc.error_code, "message": exc.message},
        ) from exc
