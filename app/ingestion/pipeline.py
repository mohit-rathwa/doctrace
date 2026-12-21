"""End-to-end ingestion orchestrator with state tracking, bounded concurrency, and partial failures."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

import pymupdf

from app.config import Settings
from app.ingestion.layout import extract_layout_evidence
from app.ingestion.ocr import needs_ocr, run_selective_ocr
from app.ingestion.pdf_parser import detect_visual_regions, render_page_png
from app.ingestion.table_extractor import (
    ExtractedTable,
    detect_and_merge_cross_page_tables,
    extract_page_tables,
)
from app.observability import log_event
from app.schemas import (
    DocumentStatus,
    EvidenceRecord,
    EvidenceType,
    IngestionMetrics,
    PageStatus,
    PageSummary,
)
from app.storage.artifacts import ArtifactStore
from app.storage.database import Database

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Processes uploaded PDFs into persistent page images and unified evidence records."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        artifacts: ArtifactStore,
        gemini_client: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.artifacts = artifacts
        self.gemini_client = gemini_client
        self._ocr_sem = threading.Semaphore(max(1, settings.max_concurrent_ocr))

    def ingest_document(self, document_id: str, pdf_bytes: bytes) -> DocumentStatus:
        """Run full document ingestion synchronously (called inline or from background worker)."""
        t0 = time.perf_counter()
        self.db.update_document_status(document_id, DocumentStatus.PROCESSING)
        metrics = IngestionMetrics()
        all_evidence: list[EvidenceRecord] = []
        tables_by_page: dict[int, list[ExtractedTable]] = {}
        visual_desc_count = 0

        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            msg = f"Failed to open PDF during ingestion: {type(exc).__name__}"
            self.db.update_document_status(document_id, DocumentStatus.FAILED, error_message=msg)
            log_event(logger, "ingestion_failed", logging.ERROR, document_id=document_id, error=msg)
            return DocumentStatus.FAILED

        try:
            page_count = doc.page_count
            for zero_idx in range(page_count):
                page_num = zero_idx + 1
                try:
                    page = doc[zero_idx]
                    page_summary, page_records, page_tables, v_in, v_out, v_desc_added = (
                        self._process_page(
                            document_id=document_id,
                            page=page,
                            page_num=page_num,
                            allow_visual_desc=(
                                self.settings.enable_visual_descriptions
                                and visual_desc_count < self.settings.max_visual_desc_pages
                            ),
                        )
                    )
                    metrics.input_tokens += v_in
                    metrics.output_tokens += v_out
                    visual_desc_count += v_desc_added
                    if page_tables:
                        tables_by_page[page_num] = page_tables
                        metrics.tables_detected += len(page_tables)
                    if page_summary.ocr_used:
                        metrics.ocr_pages += 1
                    metrics.visual_regions_detected += page_summary.visual_count
                    if page_summary.status == PageStatus.PROCESSED:
                        metrics.pages_processed += 1
                    elif page_summary.status == PageStatus.PARTIAL:
                        metrics.pages_partial += 1
                    else:
                        metrics.pages_failed += 1
                    all_evidence.extend(page_records)
                except Exception as exc:
                    metrics.pages_failed += 1
                    err_msg = f"Page processing failed ({type(exc).__name__}): {str(exc)[:180]}"
                    self.db.upsert_page(
                        document_id,
                        PageSummary(
                            page=page_num,
                            status=PageStatus.FAILED,
                            error_message=err_msg,
                        ),
                        image_relpath=None,
                    )
                    log_event(
                        logger,
                        "page_ingestion_failed",
                        logging.WARNING,
                        document_id=document_id,
                        page=page_num,
                        error_type=type(exc).__name__,
                    )

            # Cross-page table continuity linking & logical merged table creation
            merged_records = detect_and_merge_cross_page_tables(document_id, tables_by_page)
            metrics.merged_cross_page_tables = len(merged_records)
            all_evidence.extend(merged_records)

            # Persist all evidence atomically
            self.db.replace_document_evidence(document_id, all_evidence)

            # Optional embedding indexing (bounded, non-fatal if unavailable)
            if (
                self.settings.enable_embeddings
                and self.gemini_client is not None
                and self.gemini_client.is_configured
            ):
                emb_tokens = self._build_embeddings(document_id, all_evidence)
                metrics.embedding_tokens += emb_tokens

            metrics.visual_descriptions_generated = visual_desc_count
            metrics.evidence_count = len(all_evidence)
            metrics.ingestion_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            metrics.estimated_cost_usd = self.settings.estimate_cost_usd(
                metrics.input_tokens,
                metrics.output_tokens,
                metrics.embedding_tokens,
            )

            if metrics.pages_failed == page_count:
                final_status = DocumentStatus.FAILED
                err = "All pages failed during processing."
            elif metrics.pages_failed > 0 or metrics.pages_partial > 0:
                final_status = DocumentStatus.PARTIAL
                err = (
                    f"{metrics.pages_partial} partial and {metrics.pages_failed} failed page(s)."
                )
            else:
                final_status = DocumentStatus.READY
                err = None

            self.db.update_document_status(
                document_id,
                final_status,
                page_count=page_count,
                error_message=err,
                metrics=metrics,
            )
            log_event(
                logger,
                "ingestion_complete",
                logging.INFO,
                document_id=document_id,
                status=final_status.value,
                page_count=page_count,
                evidence_count=metrics.evidence_count,
                tables=metrics.tables_detected,
                merged_tables=metrics.merged_cross_page_tables,
                ocr_pages=metrics.ocr_pages,
                visual_descriptions=metrics.visual_descriptions_generated,
                ingestion_time_ms=metrics.ingestion_time_ms,
                estimated_cost_usd=metrics.estimated_cost_usd,
            )
            return final_status
        finally:
            doc.close()

    def _process_page(
        self,
        document_id: str,
        page: pymupdf.Page,
        page_num: int,
        allow_visual_desc: bool,
    ) -> tuple[PageSummary, list[EvidenceRecord], list[ExtractedTable], int, int, int]:
        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
        page_records: list[EvidenceRecord] = []
        in_tokens = 0
        out_tokens = 0
        v_desc_added = 0
        warnings: list[str] = []

        # 1. Always render page image as primary visual ground truth artifact
        png_bytes = render_page_png(page, dpi=self.settings.render_dpi)
        image_relpath = self.artifacts.save_page_image(document_id, page_num, png_bytes)

        # 2. Extract page text dictionary once for layout, tables, and visual captioning
        page_dict = page.get_text("dict")

        # 3. Tables first so prose extractor doesn't duplicate table cell text
        extracted_tables, table_rects = extract_page_tables(
            document_id=document_id,
            page=page,
            page_num=page_num,
            page_dict=page_dict,
        )
        for tab in extracted_tables:
            page_records.extend(tab.records)

        # 4. Coordinate-aware layout extraction for prose/headings
        layout_res = extract_layout_evidence(
            document_id=document_id,
            page_num=page_num,
            page_dict=page_dict,
            page_width=page_w,
            page_height=page_h,
            excluded_table_rects=table_rects,
        )
        page_records.extend(layout_res.records)

        # 5. Detect visual regions (embedded raster images + vector chart/diagram clusters)
        visual_res = detect_visual_regions(
            document_id=document_id,
            page=page,
            page_num=page_num,
            page_dict=page_dict,
            table_rects=table_rects,
        )
        page_records.extend(visual_res.records)
        visual_region_count = sum(
            1 for r in visual_res.records if r.type == EvidenceType.VISUAL_REGION
        )

        # 6. Scanned/text-sparse detection & selective OCR routing
        total_native_chars = layout_res.native_char_count + sum(
            len(t.records[0].content) for t in extracted_tables if t.records
        )
        should_ocr, is_scanned = needs_ocr(
            native_char_count=total_native_chars,
            max_image_area_ratio=visual_res.max_image_area_ratio,
            settings=self.settings,
        )
        ocr_used = False
        ocr_engine: Optional[str] = None
        page_status = PageStatus.PROCESSED
        has_visual_desc = False

        if should_ocr:
            ocr_png = render_page_png(page, dpi=self.settings.ocr_dpi)
            with self._ocr_sem:
                ocr_outcome = run_selective_ocr(
                    document_id=document_id,
                    page_num=page_num,
                    image_bytes=ocr_png,
                    mime_type="image/png",
                    settings=self.settings,
                    gemini_client=self.gemini_client,
                )
            in_tokens += ocr_outcome.input_tokens
            out_tokens += ocr_outcome.output_tokens
            if ocr_outcome.succeeded:
                ocr_used = True
                ocr_engine = ocr_outcome.engine
                page_records.extend(ocr_outcome.records)
                if any(r.type == EvidenceType.VISUAL_DESCRIPTION for r in ocr_outcome.records):
                    has_visual_desc = True
                    v_desc_added = 1
            else:
                page_status = PageStatus.PARTIAL
                if ocr_outcome.warning:
                    warnings.append(ocr_outcome.warning)

        # 7. Optional bounded ingestion-time visual descriptions (SEARCH AIDS ONLY — non-authoritative!)
        if (
            allow_visual_desc
            and visual_res.has_chart_or_diagram
            and not is_scanned
            and not has_visual_desc
            and self.gemini_client is not None
            and self.gemini_client.is_configured
        ):
            try:
                img_bytes, mime = self.artifacts.load_page_image_for_model(document_id, page_num)
                vdesc, v_in, v_out = self.gemini_client.describe_page_visuals(
                    image_bytes=img_bytes,
                    mime_type=mime,
                    page_num=page_num,
                )
                in_tokens += v_in
                out_tokens += v_out
                if vdesc.has_meaningful_visual and vdesc.searchable_description.strip():
                    labels = ", ".join(vdesc.key_labels_and_axes[:30])
                    text_parts = [f"Visual description ({vdesc.visual_type}): {vdesc.searchable_description.strip()}"]
                    if vdesc.title_or_caption.strip():
                        text_parts.insert(0, f"Caption: {vdesc.title_or_caption.strip()}")
                    if labels:
                        text_parts.append(f"Labels/Axes: {labels}")
                    page_records.append(
                        EvidenceRecord(
                            evidence_id=f"p{page_num}-vdesc-1",
                            document_id=document_id,
                            page=page_num,
                            type=EvidenceType.VISUAL_DESCRIPTION,
                            content="\n".join(text_parts),
                            context={
                                "visual_type": vdesc.visual_type,
                                "search_aid_only": True,
                            },
                            bbox=[0.0, 0.0, 1.0, 1.0],
                            extraction_method="visual_description",
                            is_authoritative=False,
                            reading_order=8500,
                            confidence=None,
                        )
                    )
                    has_visual_desc = True
                    v_desc_added = 1
            except Exception as exc:
                warnings.append(f"Visual description skipped ({type(exc).__name__}).")
                logger.warning(
                    "Visual description failed on doc=%s page=%d: %s",
                    document_id,
                    page_num,
                    type(exc).__name__,
                )

        summary = PageSummary(
            page=page_num,
            status=page_status,
            native_char_count=layout_res.native_char_count,
            ocr_used=ocr_used,
            ocr_engine=ocr_engine,
            is_scanned=is_scanned,
            is_multi_column=layout_res.is_multi_column,
            column_count=layout_res.column_count,
            layout_confidence=layout_res.layout_confidence,
            needs_visual_inspection=layout_res.needs_visual_inspection or visual_res.has_chart_or_diagram or is_scanned,
            table_count=len(extracted_tables),
            visual_count=visual_region_count,
            has_visual_description=has_visual_desc,
            width_pt=round(page_w, 2),
            height_pt=round(page_h, 2),
            error_message="; ".join(warnings) if warnings else None,
        )
        self.db.upsert_page(document_id, summary, image_relpath=image_relpath)
        return summary, page_records, extracted_tables, in_tokens, out_tokens, v_desc_added

    def _build_embeddings(self, document_id: str, records: list[EvidenceRecord]) -> int:
        """Optionally embed retrievable summaries/blocks/descriptions (not tiny individual cells)."""
        candidates = [
            r
            for r in records
            if r.type
            in {
                EvidenceType.TEXT_BLOCK,
                EvidenceType.OCR_BLOCK,
                EvidenceType.TABLE_SUMMARY,
                EvidenceType.MERGED_TABLE,
                EvidenceType.VISUAL_DESCRIPTION,
            }
            and len(r.content.strip()) >= 12
        ]
        if not candidates:
            return 0
        # Bound embedding volume for safety/cost
        candidates = candidates[:160]
        try:
            vectors, tokens = self.gemini_client.embed_texts([r.content[:1500] for r in candidates])
            mapping = {r.evidence_id: vec for r, vec in zip(candidates, vectors)}
            if mapping:
                self.db.save_embeddings(document_id, self.settings.embedding_model, mapping)
            return tokens
        except Exception as exc:
            logger.warning("Embedding generation failed for doc=%s: %s", document_id, type(exc).__name__)
            return 0
