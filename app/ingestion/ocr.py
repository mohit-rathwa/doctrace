"""Scanned-page detection and selective OCR routing.

Routing order:
1. Tesseract OCR (if installed locally or configured via TESSERACT_CMD)
2. EasyOCR (optional local fallback when ENABLE_EASYOCR=true)
3. Gemini Vision OCR fallback (if ENABLE_GEMINI_OCR_FALLBACK=true and API key configured)
4. Graceful unavailable status preserving rendered page image for multimodal reasoning.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app.config import Settings
from app.ingestion.layout import clamp_norm_bbox
from app.schemas import EvidenceRecord, EvidenceType

logger = logging.getLogger(__name__)

_WIN_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


@dataclass
class OcrOutcome:
    records: list[EvidenceRecord] = field(default_factory=list)
    engine: Optional[str] = None
    succeeded: bool = False
    warning: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0


def find_tesseract_binary(configured_cmd: Optional[str] = None) -> Optional[str]:
    if configured_cmd and Path(configured_cmd).is_file():
        return configured_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _WIN_TESSERACT_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    return None


def needs_ocr(
    native_char_count: int,
    max_image_area_ratio: float,
    settings: Settings,
) -> tuple[bool, bool]:
    """Return (should_run_ocr, is_scanned_like)."""
    if native_char_count < settings.min_native_text_chars:
        return True, True
    if (
        max_image_area_ratio >= settings.scanned_image_area_ratio
        and native_char_count < settings.scanned_max_native_chars
    ):
        return True, True
    return False, False


def _run_tesseract_tsv(
    tesseract_bin: str,
    image_bytes: bytes,
    document_id: str,
    page_num: int,
) -> list[EvidenceRecord]:
    """Invoke Tesseract CLI producing TSV word/line bounding boxes without extra pytesseract dep."""
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = Path(tmpdir) / "page.png"
        img_path.write_bytes(image_bytes)
        proc = subprocess.run(
            [tesseract_bin, str(img_path), "stdout", "--psm", "3", "tsv"],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Tesseract failed (rc={proc.returncode}): {proc.stderr.strip()[:200]}")

        from PIL import Image
        import io

        with Image.open(io.BytesIO(image_bytes)) as im:
            img_w, img_h = im.size

        lines: dict[tuple[int, int, int], list[tuple[int, int, int, int, str, float]]] = {}
        for row_idx, line in enumerate(proc.stdout.splitlines()):
            if row_idx == 0:
                continue
            parts = line.split("\t")
            if len(parts) < 12:
                continue
            level, page_no, block_no, par_no, line_no = parts[0:5]
            if level != "5":
                continue
            text = parts[11].strip()
            if not text:
                continue
            try:
                conf = float(parts[10])
                left, top, width, height = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
            except ValueError:
                continue
            if conf < 15.0:
                continue
            key = (int(block_no), int(par_no), int(line_no))
            lines.setdefault(key, []).append((left, top, left + width, top + height, text, conf))

        records: list[EvidenceRecord] = []
        for idx, (key, words) in enumerate(sorted(lines.items()), start=1):
            x0 = min(w[0] for w in words)
            y0 = min(w[1] for w in words)
            x1 = max(w[2] for w in words)
            y1 = max(w[3] for w in words)
            content = " ".join(w[4] for w in words).strip()
            avg_conf = round(sum(w[5] for w in words) / len(words) / 100.0, 3)
            if not content:
                continue
            records.append(
                EvidenceRecord(
                    evidence_id=f"p{page_num}-ocr-{idx}",
                    document_id=document_id,
                    page=page_num,
                    type=EvidenceType.OCR_BLOCK,
                    content=content,
                    context={"block_key": f"{key[0]}.{key[1]}.{key[2]}", "ocr_engine": "tesseract"},
                    bbox=clamp_norm_bbox(x0, y0, x1, y1, img_w, img_h),
                    extraction_method="ocr_tesseract",
                    is_authoritative=True,
                    reading_order=idx,
                    confidence=avg_conf,
                )
            )
        return records


_easyocr_reader: Any = None


def _run_easyocr(
    image_bytes: bytes,
    document_id: str,
    page_num: int,
) -> list[EvidenceRecord]:
    global _easyocr_reader
    import io
    import numpy as np
    from PIL import Image
    import easyocr  # type: ignore

    if _easyocr_reader is None:
        _easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = im.convert("RGB")
        img_w, img_h = rgb.size
        arr = np.array(rgb)

    results = _easyocr_reader.readtext(arr)
    records: list[EvidenceRecord] = []
    for idx, (pts, text, conf) in enumerate(results, start=1):
        clean = " ".join(str(text).split()).strip()
        if not clean or float(conf) < 0.2:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        records.append(
            EvidenceRecord(
                evidence_id=f"p{page_num}-ocr-{idx}",
                document_id=document_id,
                page=page_num,
                type=EvidenceType.OCR_BLOCK,
                content=clean,
                context={"ocr_engine": "easyocr"},
                bbox=clamp_norm_bbox(min(xs), min(ys), max(xs), max(ys), img_w, img_h),
                extraction_method="ocr_easyocr",
                is_authoritative=True,
                reading_order=idx,
                confidence=round(float(conf), 3),
            )
        )
    return records


def run_selective_ocr(
    document_id: str,
    page_num: int,
    image_bytes: bytes,
    mime_type: str,
    settings: Settings,
    gemini_client: Optional[Any] = None,
) -> OcrOutcome:
    """Execute selective OCR using best available backend with graceful degradation."""
    # 1. Tesseract (preferred local OCR with precise word/line bounding boxes)
    tesseract_bin = find_tesseract_binary(settings.tesseract_cmd)
    if tesseract_bin:
        try:
            records = _run_tesseract_tsv(tesseract_bin, image_bytes, document_id, page_num)
            if records:
                return OcrOutcome(records=records, engine="tesseract", succeeded=True)
        except Exception as exc:
            logger.warning("Tesseract OCR failed on page %d: %s", page_num, type(exc).__name__)

    # 2. Optional EasyOCR (only when explicitly enabled so no surprise weight downloads)
    if settings.enable_easyocr:
        try:
            records = _run_easyocr(image_bytes, document_id, page_num)
            if records:
                return OcrOutcome(records=records, engine="easyocr", succeeded=True)
        except Exception as exc:
            logger.warning("EasyOCR failed on page %d: %s", page_num, type(exc).__name__)

    # 3. Gemini Vision OCR fallback (bounded transcription, clearly tagged)
    if settings.enable_gemini_ocr_fallback and gemini_client is not None and gemini_client.is_configured:
        try:
            ocr_result, in_tok, out_tok = gemini_client.transcribe_scanned_page(
                image_bytes=image_bytes,
                mime_type=mime_type,
                page_num=page_num,
            )
            records: list[EvidenceRecord] = []
            order = 1
            for block_text in ocr_result.text_blocks:
                clean = " ".join(block_text.split()).strip()
                if not clean:
                    continue
                records.append(
                    EvidenceRecord(
                        evidence_id=f"p{page_num}-ocr-{order}",
                        document_id=document_id,
                        page=page_num,
                        type=EvidenceType.OCR_BLOCK,
                        content=clean,
                        context={"ocr_engine": "gemini_vision", "bbox_scope": "full_page"},
                        bbox=[0.0, 0.0, 1.0, 1.0],
                        extraction_method="ocr_gemini",
                        is_authoritative=True,
                        reading_order=order,
                        confidence=None,
                    )
                )
                order += 1
            if ocr_result.contains_table and ocr_result.table_markdown.strip():
                records.append(
                    EvidenceRecord(
                        evidence_id=f"p{page_num}-table-ocr-1",
                        document_id=document_id,
                        page=page_num,
                        type=EvidenceType.TABLE_SUMMARY,
                        content=ocr_result.table_markdown.strip(),
                        context={"ocr_engine": "gemini_vision", "bbox_scope": "full_page"},
                        bbox=[0.0, 0.0, 1.0, 1.0],
                        extraction_method="ocr_gemini_table",
                        is_authoritative=True,
                        reading_order=order,
                        confidence=None,
                    )
                )
                order += 1
            if ocr_result.contains_visual and ocr_result.visual_summary.strip():
                records.append(
                    EvidenceRecord(
                        evidence_id=f"p{page_num}-vdesc-ocr-1",
                        document_id=document_id,
                        page=page_num,
                        type=EvidenceType.VISUAL_DESCRIPTION,
                        content=ocr_result.visual_summary.strip(),
                        context={"ocr_engine": "gemini_vision", "search_aid_only": True},
                        bbox=[0.0, 0.0, 1.0, 1.0],
                        extraction_method="visual_description",
                        is_authoritative=False,
                        reading_order=order,
                        confidence=None,
                    )
                )
            if records:
                return OcrOutcome(
                    records=records,
                    engine="gemini_vision",
                    succeeded=True,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                )
        except Exception as exc:
            logger.warning("Gemini Vision OCR failed on page %d: %s", page_num, type(exc).__name__)
            return OcrOutcome(
                engine=None,
                succeeded=False,
                warning=f"OCR fallback error ({type(exc).__name__}); page image retained for multimodal inspection.",
            )

    return OcrOutcome(
        engine=None,
        succeeded=False,
        warning="No OCR backend available (install Tesseract or configure GEMINI_API_KEY). Page image retained.",
    )
