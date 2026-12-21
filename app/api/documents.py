"""REST endpoints for document upload, status inspection, pages, evidence, and deletion."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.ingestion.pdf_parser import PdfValidationError, validate_pdf_bytes
from app.observability import request_id_var
from app.schemas import (
    DeleteResponse,
    DocumentListItem,
    DocumentResponse,
    DocumentStatus,
    EvidenceRecord,
    UploadResponse,
)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_EID_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,100}$")


def resolve_session_id(
    request: Request,
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-Id"),
) -> str:
    settings = request.app.state.settings
    if x_session_id is None or x_session_id.strip() == "":
        if settings.require_session_header:
            raise HTTPException(
                status_code=401,
                detail={"error_code": "MISSING_SESSION", "message": "X-Session-Id header is required."},
            )
        return "default"
    sid = x_session_id.strip()
    if not _SAFE_SESSION_RE.match(sid):
        raise HTTPException(
            status_code=400,
            detail={"error_code": "INVALID_SESSION", "message": "X-Session-Id must be alphanumeric/hyphen/underscore (1-64 chars)."},
        )
    return sid


def _sanitize_filename(raw_name: Optional[str]) -> str:
    if not raw_name:
        return "document.pdf"
    base = Path(raw_name).name
    cleaned = re.sub(r"[^a-zA-Z0-9._ -]", "_", base).strip()
    return cleaned[:160] or "document.pdf"


@router.get("", response_model=list[DocumentListItem])
async def list_documents(
    request: Request,
    session_id: str = Depends(resolve_session_id),
) -> list[DocumentListItem]:
    db = request.app.state.db
    return db.list_documents(session_id)


@router.post("", response_model=UploadResponse, status_code=201)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Depends(resolve_session_id),
) -> UploadResponse:
    settings = request.app.state.settings
    db = request.app.state.db
    artifacts = request.app.state.artifacts
    pipeline = request.app.state.ingestion_pipeline
    req_id = request_id_var.get()

    filename = _sanitize_filename(file.filename)
    if file.content_type and file.content_type not in {
        "application/pdf",
        "application/octet-stream",
        "binary/octet-stream",
    }:
        raise HTTPException(
            status_code=415,
            detail={"error_code": "UNSUPPORTED_MEDIA_TYPE", "message": "Only PDF uploads are supported."},
        )

    # Read bounded bytes (reject oversized files cleanly before parsing)
    pdf_bytes = await file.read(settings.max_file_size_bytes + 1)
    if len(pdf_bytes) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=413,
            detail={
                "error_code": "FILE_TOO_LARGE",
                "message": f"File exceeds maximum allowed size of {settings.max_file_size_mb} MB.",
            },
        )

    try:
        page_count = validate_pdf_bytes(
            pdf_bytes=pdf_bytes,
            filename=filename,
            max_file_size_bytes=settings.max_file_size_bytes,
            max_pages=settings.max_pages,
        )
    except PdfValidationError as exc:
        status = 413 if exc.error_code == "FILE_TOO_LARGE" else 400
        raise HTTPException(
            status_code=status,
            detail={"error_code": exc.error_code, "message": exc.message},
        ) from exc

    content_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Session-scoped content deduplication
    existing = db.find_existing_by_hash(session_id, content_hash)
    if existing:
        existing_doc = db.get_document(existing["document_id"], session_id)
        if existing_doc is not None:
            return UploadResponse(
                document_id=existing_doc.document_id,
                filename=existing_doc.filename,
                content_hash=existing_doc.content_hash,
                status=existing_doc.status,
                deduplicated=True,
                page_count=existing_doc.page_count,
                ingestion_metrics=existing_doc.ingestion_metrics,
                message="Identical document already ingested in this session; returning existing record.",
                request_id=req_id,
            )

    document_id = f"doc_{uuid.uuid4().hex[:16]}"
    db.create_document(
        document_id=document_id,
        session_id=session_id,
        filename=filename,
        content_hash=content_hash,
        file_size_bytes=len(pdf_bytes),
        status=DocumentStatus.UPLOADED,
    )
    artifacts.save_pdf(document_id, pdf_bytes)

    final_status = pipeline.ingest_document(document_id, pdf_bytes)
    doc = db.get_document(document_id, session_id)

    msg = (
        "Document processed successfully."
        if final_status == DocumentStatus.READY
        else (
            "Document processed with partial page warnings; inspect pages for details."
            if final_status == DocumentStatus.PARTIAL
            else "Document processing failed."
        )
    )
    return UploadResponse(
        document_id=document_id,
        filename=filename,
        content_hash=content_hash,
        status=final_status,
        deduplicated=False,
        page_count=doc.page_count if doc else page_count,
        ingestion_metrics=doc.ingestion_metrics if doc else None,
        message=msg,
        request_id=req_id,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    request: Request,
    document_id: str,
    session_id: str = Depends(resolve_session_id),
) -> DocumentResponse:
    db = request.app.state.db
    doc = db.get_document(document_id, session_id)
    if doc is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "DOCUMENT_NOT_FOUND", "message": "Document not found."},
        )
    return doc


@router.get("/{document_id}/pages/{page_number}")
async def get_page_image(
    request: Request,
    document_id: str,
    page_number: int,
    session_id: str = Depends(resolve_session_id),
) -> FileResponse:
    db = request.app.state.db
    artifacts = request.app.state.artifacts
    row = db.get_document_row(document_id, session_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "DOCUMENT_NOT_FOUND", "message": "Document not found."},
        )
    if page_number < 1 or page_number > max(1, row["page_count"]):
        raise HTTPException(
            status_code=404,
            detail={"error_code": "PAGE_NOT_FOUND", "message": f"Page {page_number} does not exist."},
        )
    img_path = artifacts.get_page_image_path(document_id, page_number)
    if img_path is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "PAGE_IMAGE_MISSING", "message": f"Rendered image for page {page_number} is unavailable."},
        )
    return FileResponse(path=str(img_path), media_type="image/png")


@router.get("/{document_id}/evidence/{evidence_id}", response_model=EvidenceRecord)
async def get_evidence_record(
    request: Request,
    document_id: str,
    evidence_id: str,
    session_id: str = Depends(resolve_session_id),
) -> EvidenceRecord:
    if not _SAFE_EID_RE.match(evidence_id):
        raise HTTPException(
            status_code=400,
            detail={"error_code": "INVALID_EVIDENCE_ID", "message": "Invalid evidence identifier."},
        )
    db = request.app.state.db
    row = db.get_document_row(document_id, session_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "DOCUMENT_NOT_FOUND", "message": "Document not found."},
        )
    rec = db.get_evidence(document_id, evidence_id)
    if rec is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "EVIDENCE_NOT_FOUND", "message": f"Evidence '{evidence_id}' not found."},
        )
    return rec


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(
    request: Request,
    document_id: str,
    session_id: str = Depends(resolve_session_id),
) -> DeleteResponse:
    db = request.app.state.db
    artifacts = request.app.state.artifacts
    req_id = request_id_var.get()

    deleted = db.delete_document(document_id, session_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "DOCUMENT_NOT_FOUND", "message": "Document not found."},
        )
    removed = artifacts.delete_document_artifacts(document_id)
    return DeleteResponse(
        document_id=document_id,
        deleted=True,
        artifacts_removed=removed,
        request_id=req_id,
    )
