"""Typed Pydantic schemas for unified evidence, API contracts, and model outputs."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    UPLOADED = "UPLOADED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class PageStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSED = "PROCESSED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class EvidenceType(str, Enum):
    TEXT_BLOCK = "text_block"
    OCR_BLOCK = "ocr_block"
    TABLE_CELL = "table_cell"
    TABLE_SUMMARY = "table_summary"
    MERGED_TABLE = "merged_table"
    VISUAL_REGION = "visual_region"
    VISUAL_DESCRIPTION = "visual_description"
    PAGE_IMAGE = "page_image"


class EvidenceStatus(str, Enum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    AMBIGUOUS = "ambiguous"


class ReasoningType(str, Enum):
    EXTRACTION = "extraction"
    VISUAL = "visual"
    CALCULATION = "calculation"
    COMPARISON = "comparison"
    CROSS_PAGE = "cross_page"
    SYNTHESIS = "synthesis"
    ABSTENTION = "abstention"


CalculationOperation = Literal[
    "sum",
    "average",
    "min",
    "max",
    "difference",
    "ratio",
    "percentage_change",
    "comparison",
    "product",
]


class EvidenceRecord(BaseModel):
    """Canonical representation for every extracted document artifact."""

    evidence_id: str
    document_id: str
    page: int
    type: EvidenceType
    content: str
    context: dict[str, Any] = Field(default_factory=dict)
    bbox: Optional[list[float]] = None  # normalized [x0, y0, x1, y1] in 0..1
    extraction_method: str
    is_authoritative: bool = True
    reading_order: int = 0
    confidence: Optional[float] = None
    source_evidence_ids: list[str] = Field(default_factory=list)


class CitedEvidence(BaseModel):
    """Evidence citation returned to API consumers."""

    evidence_id: str
    page: int
    type: str
    quote: Optional[str] = None
    description: Optional[str] = None
    bbox: Optional[list[float]] = None
    extraction_method: Optional[str] = None
    verified: bool = False
    quote_match_score: Optional[float] = None


class CalculationOperand(BaseModel):
    """One validated operand supplied to the deterministic calculator."""

    label: str
    raw_value: str
    value: Optional[str] = None  # stringified Decimal for exact JSON representation
    unit: Optional[str] = None
    evidence_id: str
    page: int
    verified_in_evidence: bool = False


class CalculationTrace(BaseModel):
    """Auditable trace of a Python Decimal computation."""

    operation: CalculationOperation
    operands: list[CalculationOperand]
    result: str
    unit: Optional[str] = None
    formula: str
    formatted_result: str


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class ValidationReport(BaseModel):
    all_passed: bool
    checks: list[ValidationCheck] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    recovery_recommended: bool = False


class TelemetrySummary(BaseModel):
    request_id: str
    model_name: str
    latency_ms: float
    retrieval_ms: float = 0.0
    reasoning_ms: float = 0.0
    validation_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    estimated_cost_usd: float = 0.0
    pricing_note: str = "Approximate estimate based on configured token pricing."
    pages_retrieved: list[int] = Field(default_factory=list)
    images_attached: list[int] = Field(default_factory=list)
    reasoning_mode: str = "text_only"
    recovery_attempted: bool = False
    gemini_calls: int = 0


# --- API request & response schemas ---


class PageSummary(BaseModel):
    page: int
    status: PageStatus
    native_char_count: int = 0
    ocr_used: bool = False
    ocr_engine: Optional[str] = None
    is_scanned: bool = False
    is_multi_column: bool = False
    column_count: int = 1
    layout_confidence: float = 1.0
    needs_visual_inspection: bool = False
    table_count: int = 0
    visual_count: int = 0
    has_visual_description: bool = False
    width_pt: float = 0.0
    height_pt: float = 0.0
    error_message: Optional[str] = None


class IngestionMetrics(BaseModel):
    ingestion_time_ms: float = 0.0
    pages_processed: int = 0
    pages_partial: int = 0
    pages_failed: int = 0
    ocr_pages: int = 0
    tables_detected: int = 0
    merged_cross_page_tables: int = 0
    visual_regions_detected: int = 0
    visual_descriptions_generated: int = 0
    evidence_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    estimated_cost_usd: float = 0.0


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    content_hash: str
    status: DocumentStatus
    deduplicated: bool = False
    page_count: int = 0
    ingestion_metrics: Optional[IngestionMetrics] = None
    message: str = ""
    request_id: str


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    content_hash: str
    status: DocumentStatus
    page_count: int
    file_size_bytes: int
    created_at: datetime
    updated_at: datetime
    error_message: Optional[str] = None
    ingestion_metrics: IngestionMetrics = Field(default_factory=IngestionMetrics)
    pages: list[PageSummary] = Field(default_factory=list)


class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    status: DocumentStatus
    page_count: int
    evidence_count: int = 0
    created_at: datetime


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    force_visual: bool = False
    # Ablation / debugging toggles (default: full DocTrace pipeline)
    enable_visual: bool = True
    enable_validator: bool = True
    enable_calculator: bool = True


class AskResponse(BaseModel):
    answer: Optional[str]
    evidence_status: EvidenceStatus
    source_pages: list[int] = Field(default_factory=list)
    evidence: list[CitedEvidence] = Field(default_factory=list)
    reasoning_type: ReasoningType
    reason: Optional[str] = None
    calculation: Optional[CalculationTrace] = None
    validation: Optional[ValidationReport] = None
    telemetry: TelemetrySummary
    request_id: str


class DeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    artifacts_removed: bool
    request_id: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    gemini_configured: bool
    gemini_model: str
    tesseract_available: bool
    easyocr_enabled: bool
    embeddings_enabled: bool
    visual_descriptions_enabled: bool
    db_ok: bool


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    detail: Optional[str] = None
    request_id: Optional[str] = None


# --- Flat structured schemas sent to Gemini response_schema ---


class ModelEvidenceRef(BaseModel):
    evidence_id: str
    page: int
    quote: str = ""
    description: str = ""


class ModelOperand(BaseModel):
    label: str
    raw_value: str
    unit: str = ""
    evidence_id: str
    page: int


class ModelRawAnswer(BaseModel):
    """Structured output schema produced by Gemini (kept flat for compatibility)."""

    evidence_status: Literal["sufficient", "insufficient", "ambiguous"]
    answer: str = ""
    reason: str = ""
    reasoning_type: Literal[
        "extraction",
        "visual",
        "calculation",
        "comparison",
        "cross_page",
        "synthesis",
        "abstention",
    ]
    cited_evidence: list[ModelEvidenceRef] = Field(default_factory=list)
    needs_calculation: bool = False
    calculation_operation: Literal[
        "none",
        "sum",
        "average",
        "min",
        "max",
        "difference",
        "ratio",
        "percentage_change",
        "comparison",
        "product",
    ] = "none"
    calculation_operands: list[ModelOperand] = Field(default_factory=list)
    request_more_evidence: bool = False
    needs_visual_inspection: bool = False
    missing_info_note: str = ""


class ClaimVerificationResult(BaseModel):
    """Result schema for Check 7 (model-assisted material claim support)."""

    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    explanation: str = ""


class VisualDescriptionResult(BaseModel):
    """Non-authoritative ingestion-time summary for retrieving charts/diagrams."""

    has_meaningful_visual: bool
    visual_type: str = "other"
    title_or_caption: str = ""
    searchable_description: str = ""
    key_labels_and_axes: list[str] = Field(default_factory=list)


class OcrTranscriptionResult(BaseModel):
    """Structured OCR transcription for Gemini Vision OCR fallback."""

    text_blocks: list[str] = Field(default_factory=list)
    contains_table: bool = False
    table_markdown: str = ""
    contains_visual: bool = False
    visual_summary: str = ""
