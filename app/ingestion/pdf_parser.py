"""PDF validation, rendering, and visual region (image/chart/diagram) detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pymupdf

from app.ingestion.layout import clamp_norm_bbox
from app.schemas import EvidenceRecord, EvidenceType

_VISUAL_CAPTION_RE = re.compile(
    r"^(?:fig(?:ure)?|chart|graph|diagram|exhibit|image|schematic|illustration)\s*[\w.\-]*[:\-\s].{0,160}$",
    re.IGNORECASE,
)


class PdfValidationError(Exception):
    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass
class VisualDetectionResult:
    records: list[EvidenceRecord] = field(default_factory=list)
    max_image_area_ratio: float = 0.0
    has_chart_or_diagram: bool = False


def validate_pdf_bytes(
    pdf_bytes: bytes,
    filename: str,
    max_file_size_bytes: int,
    max_pages: int,
) -> int:
    """Validate uploaded PDF bytes before ingestion. Returns page count."""
    if not pdf_bytes:
        raise PdfValidationError("EMPTY_FILE", "Uploaded file is empty.")
    if len(pdf_bytes) > max_file_size_bytes:
        raise PdfValidationError(
            "FILE_TOO_LARGE",
            f"File exceeds maximum allowed size of {max_file_size_bytes // (1024 * 1024)} MB.",
        )
    if not pdf_bytes.lstrip()[:5].startswith(b"%PDF-"):
        raise PdfValidationError("INVALID_PDF", "Uploaded file does not have a valid PDF header.")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PdfValidationError("CORRUPT_PDF", f"PDF could not be opened: {type(exc).__name__}") from exc

    try:
        if doc.is_encrypted:
            raise PdfValidationError("ENCRYPTED_PDF", "Password-protected/encrypted PDFs are not supported.")
        page_count = doc.page_count
        if page_count <= 0:
            raise PdfValidationError("EMPTY_PDF", "PDF contains zero pages.")
        if page_count > max_pages:
            raise PdfValidationError(
                "TOO_MANY_PAGES",
                f"PDF has {page_count} pages, exceeding the configured limit of {max_pages}.",
            )
        return page_count
    finally:
        doc.close()


def render_page_png(page: pymupdf.Page, dpi: int = 150) -> bytes:
    scale = dpi / 72.0
    matrix = pymupdf.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return pix.tobytes("png")


def _rect_iou_or_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _find_visual_caption(
    page_dict: dict[str, Any],
    region_bbox: tuple[float, float, float, float],
) -> str:
    rx0, ry0, rx1, ry1 = region_bbox
    candidates: list[tuple[float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bx0, by0, bx1, by1 = block.get("bbox", (0, 0, 0, 0))
        if bx1 < rx0 - 50 or bx0 > rx1 + 50:
            continue
        # Caption may sit immediately below or above visual region
        dist_below = by0 - ry1
        dist_above = ry0 - by1
        dist = None
        if -6 <= dist_below <= 55:
            dist = abs(dist_below)
        elif -6 <= dist_above <= 55:
            dist = abs(dist_above) + 10.0  # slight preference for caption below
        if dist is None:
            continue
        text = " ".join(
            "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
            for line in block.get("lines", [])
        ).strip()
        if text and _VISUAL_CAPTION_RE.match(text):
            candidates.append((dist, text))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _cluster_vector_drawings(
    page: pymupdf.Page,
    table_rects: list[tuple[float, float, float, float]],
    page_w: float,
    page_h: float,
) -> list[tuple[float, float, float, float]]:
    """Cluster non-table vector drawing primitives into candidate chart/diagram bounding boxes."""
    try:
        drawings = page.get_drawings()
    except Exception:
        return []
    if not drawings:
        return []

    page_area = max(1.0, page_w * page_h)
    boxes: list[tuple[float, float, float, float]] = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
        bw, bh = x1 - x0, y1 - y0
        # Skip huge full-page background fills/borders and tiny specks
        if bw * bh > 0.85 * page_area or (bw < 3 and bh < 3):
            continue
        # Skip thin page-spanning divider rules
        if (bh < 3 and bw > 0.55 * page_w) or (bw < 3 and bh > 0.55 * page_h):
            continue
        if any(_rect_iou_or_overlap((x0, y0, x1, y1), tr) > 0.65 for tr in table_rects):
            continue
        boxes.append((x0, y0, x1, y1))

    if len(boxes) < 4:
        return []

    # Iterative union of nearby/overlapping drawing boxes (margin = 18pt)
    margin = 18.0
    clusters: list[tuple[float, float, float, float, int]] = [(b[0], b[1], b[2], b[3], 1) for b in boxes]
    changed = True
    while changed:
        changed = False
        new_clusters: list[tuple[float, float, float, float, int]] = []
        used = [False] * len(clusters)
        for i in range(len(clusters)):
            if used[i]:
                continue
            cx0, cy0, cx1, cy1, cnt = clusters[i]
            used[i] = True
            for j in range(i + 1, len(clusters)):
                if used[j]:
                    continue
                ox0, oy0, ox1, oy1, ocnt = clusters[j]
                if not (
                    ox1 < cx0 - margin
                    or ox0 > cx1 + margin
                    or oy1 < cy0 - margin
                    or oy0 > cy1 + margin
                ):
                    cx0 = min(cx0, ox0)
                    cy0 = min(cy0, oy0)
                    cx1 = max(cx1, ox1)
                    cy1 = max(cy1, oy1)
                    cnt += ocnt
                    used[j] = True
                    changed = True
            new_clusters.append((cx0, cy0, cx1, cy1, cnt))
        clusters = new_clusters

    results: list[tuple[float, float, float, float]] = []
    for x0, y0, x1, y1, cnt in clusters:
        bw, bh = x1 - x0, y1 - y0
        area_ratio = (bw * bh) / page_area
        if cnt >= 4 and bw >= 80 and bh >= 50 and 0.03 <= area_ratio <= 0.85:
            if not any(_rect_iou_or_overlap((x0, y0, x1, y1), tr) > 0.70 for tr in table_rects):
                results.append((x0, y0, x1, y1))
    return results


def detect_visual_regions(
    document_id: str,
    page: pymupdf.Page,
    page_num: int,
    page_dict: dict[str, Any],
    table_rects: list[tuple[float, float, float, float]],
    base_reading_order: int = 8000,
) -> VisualDetectionResult:
    """Detect embedded raster images and vector chart/diagram clusters on a page."""
    page_w = float(page.rect.width)
    page_h = float(page.rect.height)
    page_area = max(1.0, page_w * page_h)
    detected_boxes: list[tuple[tuple[float, float, float, float], str]] = []
    max_img_ratio = 0.0

    # 1. Raster images
    try:
        seen_xrefs: set[int] = set()
        for img_info in page.get_images(full=True):
            xref = int(img_info[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            rects = page.get_image_rects(xref)
            for rect in rects:
                x0, y0, x1, y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
                bw, bh = x1 - x0, y1 - y0
                ratio = (bw * bh) / page_area
                max_img_ratio = max(max_img_ratio, ratio)
                if bw >= 50 and bh >= 35 and ratio >= 0.015:
                    detected_boxes.append(((x0, y0, x1, y1), "embedded_image"))
    except Exception:
        pass

    # 2. Vector graphics clusters (charts, plots, technical diagrams)
    for vec_box in _cluster_vector_drawings(page, table_rects, page_w, page_h):
        if any(_rect_iou_or_overlap(vec_box, existing) > 0.65 for existing, _ in detected_boxes):
            continue
        detected_boxes.append((vec_box, "vector_figure"))

    # Sort top-to-bottom
    detected_boxes.sort(key=lambda item: (round(item[0][1], 1), round(item[0][0], 1)))

    records: list[EvidenceRecord] = []
    for idx, (box, kind) in enumerate(detected_boxes, start=1):
        caption = _find_visual_caption(page_dict, box)
        label = f"Visual region {idx}" + (f" ({caption})" if caption else f" ({kind.replace('_', ' ')})")
        records.append(
            EvidenceRecord(
                evidence_id=f"p{page_num}-visual-{idx}",
                document_id=document_id,
                page=page_num,
                type=EvidenceType.VISUAL_REGION,
                content=label,
                context={
                    "visual_kind": kind,
                    "caption": caption,
                    "area_ratio": round(((box[2] - box[0]) * (box[3] - box[1])) / page_area, 3),
                },
                bbox=clamp_norm_bbox(box[0], box[1], box[2], box[3], page_w, page_h),
                extraction_method="visual_region",
                is_authoritative=True,
                reading_order=base_reading_order + idx,
                confidence=0.80 if caption else 0.65,
            )
        )

    # Always emit a full-page visual anchor record so visual answers have a guaranteed verifiable ID
    # when a region bbox cannot be isolated precisely.
    records.append(
        EvidenceRecord(
            evidence_id=f"p{page_num}-page-image",
            document_id=document_id,
            page=page_num,
            type=EvidenceType.PAGE_IMAGE,
            content=f"Full rendered image of page {page_num}",
            context={"visual_kind": "full_page"},
            bbox=[0.0, 0.0, 1.0, 1.0],
            extraction_method="page_render",
            is_authoritative=True,
            reading_order=base_reading_order + len(detected_boxes) + 1,
            confidence=1.0,
        )
    )

    return VisualDetectionResult(
        records=records,
        max_image_area_ratio=round(max_img_ratio, 3),
        has_chart_or_diagram=len(detected_boxes) > 0,
    )
