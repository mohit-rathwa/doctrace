"""SQLite persistent store for documents, pages, unified evidence, embeddings, and telemetry."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.schemas import (
    DocumentListItem,
    DocumentResponse,
    DocumentStatus,
    EvidenceRecord,
    EvidenceType,
    IngestionMetrics,
    PageStatus,
    PageSummary,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thread-safe SQLite repository with WAL mode and cascading deletes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    filename TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    ingestion_metrics_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_docs_session_hash
                    ON documents(session_id, content_hash);

                CREATE TABLE IF NOT EXISTS pages (
                    document_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    native_char_count INTEGER NOT NULL DEFAULT 0,
                    ocr_used INTEGER NOT NULL DEFAULT 0,
                    ocr_engine TEXT,
                    is_scanned INTEGER NOT NULL DEFAULT 0,
                    is_multi_column INTEGER NOT NULL DEFAULT 0,
                    column_count INTEGER NOT NULL DEFAULT 1,
                    layout_confidence REAL NOT NULL DEFAULT 1.0,
                    needs_visual_inspection INTEGER NOT NULL DEFAULT 0,
                    table_count INTEGER NOT NULL DEFAULT 0,
                    visual_count INTEGER NOT NULL DEFAULT 0,
                    has_visual_description INTEGER NOT NULL DEFAULT 0,
                    width_pt REAL NOT NULL DEFAULT 0.0,
                    height_pt REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT,
                    image_relpath TEXT,
                    PRIMARY KEY (document_id, page),
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS evidence (
                    document_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    bbox_json TEXT,
                    extraction_method TEXT NOT NULL,
                    is_authoritative INTEGER NOT NULL DEFAULT 1,
                    reading_order INTEGER NOT NULL DEFAULT 0,
                    confidence REAL,
                    source_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (document_id, evidence_id),
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_evidence_doc_page
                    ON evidence(document_id, page);
                CREATE INDEX IF NOT EXISTS idx_evidence_doc_type
                    ON evidence(document_id, type);

                CREATE TABLE IF NOT EXISTS embeddings (
                    document_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    PRIMARY KEY (document_id, evidence_id, model_name),
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS query_logs (
                    request_id TEXT PRIMARY KEY,
                    document_id TEXT,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    question_hash TEXT NOT NULL,
                    evidence_status TEXT,
                    reasoning_type TEXT,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    recovery_attempted INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Documents ---

    def create_document(
        self,
        document_id: str,
        session_id: str,
        filename: str,
        content_hash: str,
        file_size_bytes: int,
        status: DocumentStatus = DocumentStatus.UPLOADED,
    ) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    document_id, session_id, filename, content_hash, status,
                    page_count, file_size_bytes, error_message,
                    ingestion_metrics_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, NULL, '{}', ?, ?)
                """,
                (document_id, session_id, filename, content_hash, status.value, file_size_bytes, now, now),
            )
            self._conn.commit()

    def find_existing_by_hash(self, session_id: str, content_hash: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE session_id = ? AND content_hash = ?
                  AND status IN ('UPLOADED', 'PROCESSING', 'READY', 'PARTIAL')
                ORDER BY created_at DESC LIMIT 1
                """,
                (session_id, content_hash),
            ).fetchone()
            return dict(row) if row else None

    def update_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
        page_count: Optional[int] = None,
        error_message: Optional[str] = None,
        metrics: Optional[IngestionMetrics] = None,
    ) -> None:
        now = _utc_now_iso()
        sets = ["status = ?", "updated_at = ?", "error_message = ?"]
        params: list[Any] = [status.value, now, error_message]
        if page_count is not None:
            sets.append("page_count = ?")
            params.append(page_count)
        if metrics is not None:
            sets.append("ingestion_metrics_json = ?")
            params.append(metrics.model_dump_json())
        params.append(document_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE documents SET {', '.join(sets)} WHERE document_id = ?",
                params,
            )
            self._conn.commit()

    def get_document_row(self, document_id: str, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ? AND session_id = ?",
                (document_id, session_id),
            ).fetchone()
            return dict(row) if row else None

    def get_document(self, document_id: str, session_id: str) -> Optional[DocumentResponse]:
        row = self.get_document_row(document_id, session_id)
        if not row:
            return None
        pages = self.get_pages(document_id)
        metrics_data = json.loads(row.get("ingestion_metrics_json") or "{}")
        return DocumentResponse(
            document_id=row["document_id"],
            filename=row["filename"],
            content_hash=row["content_hash"],
            status=DocumentStatus(row["status"]),
            page_count=row["page_count"],
            file_size_bytes=row["file_size_bytes"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            error_message=row.get("error_message"),
            ingestion_metrics=IngestionMetrics(**metrics_data) if metrics_data else IngestionMetrics(),
            pages=pages,
        )

    def list_documents(self, session_id: str) -> list[DocumentListItem]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.document_id, d.filename, d.status, d.page_count, d.created_at,
                       (SELECT COUNT(*) FROM evidence e WHERE e.document_id = d.document_id) AS evidence_count
                FROM documents d
                WHERE d.session_id = ?
                ORDER BY d.created_at DESC
                """,
                (session_id,),
            ).fetchall()
        return [
            DocumentListItem(
                document_id=r["document_id"],
                filename=r["filename"],
                status=DocumentStatus(r["status"]),
                page_count=r["page_count"],
                evidence_count=r["evidence_count"],
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    def delete_document(self, document_id: str, session_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM documents WHERE document_id = ? AND session_id = ?",
                (document_id, session_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    # --- Pages ---

    def upsert_page(self, document_id: str, summary: PageSummary, image_relpath: Optional[str]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pages (
                    document_id, page, status, native_char_count, ocr_used, ocr_engine,
                    is_scanned, is_multi_column, column_count, layout_confidence,
                    needs_visual_inspection, table_count, visual_count,
                    has_visual_description, width_pt, height_pt, error_message, image_relpath
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id, page) DO UPDATE SET
                    status=excluded.status,
                    native_char_count=excluded.native_char_count,
                    ocr_used=excluded.ocr_used,
                    ocr_engine=excluded.ocr_engine,
                    is_scanned=excluded.is_scanned,
                    is_multi_column=excluded.is_multi_column,
                    column_count=excluded.column_count,
                    layout_confidence=excluded.layout_confidence,
                    needs_visual_inspection=excluded.needs_visual_inspection,
                    table_count=excluded.table_count,
                    visual_count=excluded.visual_count,
                    has_visual_description=excluded.has_visual_description,
                    width_pt=excluded.width_pt,
                    height_pt=excluded.height_pt,
                    error_message=excluded.error_message,
                    image_relpath=excluded.image_relpath
                """,
                (
                    document_id,
                    summary.page,
                    summary.status.value,
                    summary.native_char_count,
                    int(summary.ocr_used),
                    summary.ocr_engine,
                    int(summary.is_scanned),
                    int(summary.is_multi_column),
                    summary.column_count,
                    summary.layout_confidence,
                    int(summary.needs_visual_inspection),
                    summary.table_count,
                    summary.visual_count,
                    int(summary.has_visual_description),
                    summary.width_pt,
                    summary.height_pt,
                    summary.error_message,
                    image_relpath,
                ),
            )
            self._conn.commit()

    def get_pages(self, document_id: str) -> list[PageSummary]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pages WHERE document_id = ? ORDER BY page ASC",
                (document_id,),
            ).fetchall()
        return [
            PageSummary(
                page=r["page"],
                status=PageStatus(r["status"]),
                native_char_count=r["native_char_count"],
                ocr_used=bool(r["ocr_used"]),
                ocr_engine=r["ocr_engine"],
                is_scanned=bool(r["is_scanned"]),
                is_multi_column=bool(r["is_multi_column"]),
                column_count=r["column_count"],
                layout_confidence=r["layout_confidence"],
                needs_visual_inspection=bool(r["needs_visual_inspection"]),
                table_count=r["table_count"],
                visual_count=r["visual_count"],
                has_visual_description=bool(r["has_visual_description"]),
                width_pt=r["width_pt"],
                height_pt=r["height_pt"],
                error_message=r["error_message"],
            )
            for r in rows
        ]

    # --- Evidence ---

    def replace_document_evidence(self, document_id: str, records: list[EvidenceRecord]) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM evidence WHERE document_id = ?", (document_id,))
            self._conn.executemany(
                """
                INSERT INTO evidence (
                    document_id, evidence_id, page, type, content, context_json,
                    bbox_json, extraction_method, is_authoritative, reading_order,
                    confidence, source_evidence_ids_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.document_id,
                        r.evidence_id,
                        r.page,
                        r.type.value,
                        r.content,
                        json.dumps(r.context),
                        json.dumps(r.bbox) if r.bbox is not None else None,
                        r.extraction_method,
                        int(r.is_authoritative),
                        r.reading_order,
                        r.confidence,
                        json.dumps(r.source_evidence_ids),
                    )
                    for r in records
                ],
            )
            self._conn.commit()

    def _row_to_evidence(self, r: sqlite3.Row) -> EvidenceRecord:
        bbox_raw = r["bbox_json"]
        return EvidenceRecord(
            evidence_id=r["evidence_id"],
            document_id=r["document_id"],
            page=r["page"],
            type=EvidenceType(r["type"]),
            content=r["content"],
            context=json.loads(r["context_json"] or "{}"),
            bbox=json.loads(bbox_raw) if bbox_raw else None,
            extraction_method=r["extraction_method"],
            is_authoritative=bool(r["is_authoritative"]),
            reading_order=r["reading_order"],
            confidence=r["confidence"],
            source_evidence_ids=json.loads(r["source_evidence_ids_json"] or "[]"),
        )

    def get_evidence(self, document_id: str, evidence_id: str) -> Optional[EvidenceRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM evidence WHERE document_id = ? AND evidence_id = ?",
                (document_id, evidence_id),
            ).fetchone()
        return self._row_to_evidence(row) if row else None

    def get_document_evidence(
        self,
        document_id: str,
        pages: Optional[list[int]] = None,
    ) -> list[EvidenceRecord]:
        with self._lock:
            if pages:
                placeholders = ",".join("?" for _ in pages)
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM evidence
                    WHERE document_id = ? AND page IN ({placeholders})
                    ORDER BY page ASC, reading_order ASC, evidence_id ASC
                    """,
                    [document_id, *pages],
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM evidence
                    WHERE document_id = ?
                    ORDER BY page ASC, reading_order ASC, evidence_id ASC
                    """,
                    (document_id,),
                ).fetchall()
        return [self._row_to_evidence(r) for r in rows]

    # --- Embeddings ---

    def save_embeddings(
        self,
        document_id: str,
        model_name: str,
        vectors: dict[str, list[float]],
    ) -> None:
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO embeddings (document_id, evidence_id, model_name, vector_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(document_id, evidence_id, model_name)
                DO UPDATE SET vector_json=excluded.vector_json
                """,
                [
                    (document_id, eid, model_name, json.dumps(vec))
                    for eid, vec in vectors.items()
                ],
            )
            self._conn.commit()

    def get_embeddings(self, document_id: str, model_name: str) -> dict[str, list[float]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT evidence_id, vector_json FROM embeddings WHERE document_id = ? AND model_name = ?",
                (document_id, model_name),
            ).fetchall()
        return {r["evidence_id"]: json.loads(r["vector_json"]) for r in rows}

    # --- Query telemetry ---

    def log_query(
        self,
        request_id: str,
        document_id: Optional[str],
        session_id: str,
        question: str,
        evidence_status: Optional[str],
        reasoning_type: Optional[str],
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        recovery_attempted: bool,
        error_code: Optional[str] = None,
    ) -> None:
        q_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO query_logs (
                    request_id, document_id, session_id, question_hash,
                    evidence_status, reasoning_type, latency_ms, input_tokens,
                    output_tokens, estimated_cost_usd, recovery_attempted,
                    error_code, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    document_id,
                    session_id,
                    q_hash,
                    evidence_status,
                    reasoning_type,
                    round(latency_ms, 2),
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    int(recovery_attempted),
                    error_code,
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()
