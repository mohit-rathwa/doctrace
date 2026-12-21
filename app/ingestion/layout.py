"""Coordinate-aware layout analysis and multi-column reading order reconstruction.

Uses geometric column detection (full-width spanning bands vs column streams).
Flags low-confidence/ambiguous layouts so reasoning can fall back to the page image.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.schemas import EvidenceRecord, EvidenceType


@dataclass
class RawTextBlock:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    is_header_like: bool = False
    max_font_size: float = 0.0


@dataclass
class LayoutResult:
    records: list[EvidenceRecord] = field(default_factory=list)
    is_multi_column: bool = False
    column_count: int = 1
    layout_confidence: float = 1.0
    needs_visual_inspection: bool = False
    native_char_count: int = 0


def clamp_norm_bbox(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: float,
    height: float,
) -> list[float]:
    if width <= 0 or height <= 0:
        return [0.0, 0.0, 1.0, 1.0]
    nx0 = max(0.0, min(1.0, x0 / width))
    ny0 = max(0.0, min(1.0, y0 / height))
    nx1 = max(nx0, min(1.0, x1 / width))
    ny1 = max(ny0, min(1.0, y1 / height))
    return [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)]


def _normalize_whitespace(text: str) -> str:
    # Fix soft line-break hyphenations cleanly while preserving paragraph breaks
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def _extract_raw_blocks(
    page_dict: dict[str, Any],
    excluded_rects: Optional[list[tuple[float, float, float, float]]] = None,
) -> list[RawTextBlock]:
    blocks: list[RawTextBlock] = []
    excluded = excluded_rects or []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # text blocks only
            continue
        bx0, by0, bx1, by1 = block.get("bbox", (0, 0, 0, 0))
        if bx1 <= bx0 or by1 <= by0:
            continue
        # Skip text strictly inside extracted native tables so tables aren't double-counted as prose
        if _rect_mostly_inside_any((bx0, by0, bx1, by1), excluded, threshold=0.65):
            continue

        lines_text: list[str] = []
        max_size = 0.0
        for line in block.get("lines", []):
            spans_text = []
            for span in line.get("spans", []):
                st = span.get("text", "")
                if st:
                    spans_text.append(st)
                    max_size = max(max_size, float(span.get("size", 0.0)))
            joined = "".join(spans_text).strip()
            if joined:
                lines_text.append(joined)
        text = _normalize_whitespace("\n".join(lines_text))
        if not text:
            continue
        blocks.append(
            RawTextBlock(
                x0=float(bx0),
                y0=float(by0),
                x1=float(bx1),
                y1=float(by1),
                text=text,
                max_font_size=max_size,
            )
        )
    return blocks


def _overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _rect_mostly_inside_any(
    rect: tuple[float, float, float, float],
    regions: list[tuple[float, float, float, float]],
    threshold: float = 0.65,
) -> bool:
    area = max(1e-6, (rect[2] - rect[0]) * (rect[3] - rect[1]))
    for reg in regions:
        if _overlap_area(rect, reg) / area >= threshold:
            return True
    return False


def _detect_columns(blocks: list[RawTextBlock], page_width: float) -> tuple[int, list[float], float]:
    """Detect 1, 2, or 3 column layout via horizontal projection of narrow blocks.

    Returns (column_count, x_split_boundaries, confidence).
    """
    if len(blocks) < 4 or page_width <= 0:
        return 1, [], 1.0

    # Exclude lone headings/titles that cross the center without sitting beside another block.
    # True multi-column body blocks share a vertical band with at least one sibling block.
    narrow_all = [b for b in blocks if (b.x1 - b.x0) < 0.56 * page_width]
    if len(narrow_all) < 3:
        return 1, [], 0.95

    narrow = [
        b
        for i, b in enumerate(narrow_all)
        if any(
            i != j and min(b.y1, other.y1) - max(b.y0, other.y0) >= 5.0
            for j, other in enumerate(narrow_all)
        )
    ]
    if len(narrow) < 2:
        narrow = narrow_all

    # Build horizontal occupancy bins (100 bins across page width)
    bins = [0] * 100
    for b in narrow:
        start = max(0, min(99, int((b.x0 / page_width) * 100)))
        end = max(start + 1, min(100, int((b.x1 / page_width) * 100)))
        for i in range(start, end):
            bins[i] += 1

    # Inspect central gutters (38%..62% of page) for 2-column split
    mid_gaps = [i for i in range(38, 63) if bins[i] == 0]
    if len(mid_gaps) >= 2:
        split_bin = (mid_gaps[0] + mid_gaps[-1]) / 2.0
        split_x = (split_bin / 100.0) * page_width
        left = [b for b in narrow if b.x1 <= split_x + page_width * 0.03]
        right = [b for b in narrow if b.x0 >= split_x - page_width * 0.03]
        if len(left) >= 1 and len(right) >= 1 and (len(left) + len(right)) >= 3:
            # Verify vertical overlap between columns so side-by-side labels don't fool us
            v_overlaps = 0
            for lb in left:
                for rb in right:
                    if min(lb.y1, rb.y1) - max(lb.y0, rb.y0) > 10:
                        v_overlaps += 1
            if v_overlaps >= 1:
                confidence = min(0.95, 0.72 + 0.05 * min(4, len(mid_gaps)))
                return 2, [split_x], confidence

    # Check 3-column split via two distinct gutters around ~33% and ~66%
    g1 = [i for i in range(25, 42) if bins[i] == 0]
    g2 = [i for i in range(58, 76) if bins[i] == 0]
    if len(g1) >= 2 and len(g2) >= 2:
        sx1 = (((g1[0] + g1[-1]) / 2.0) / 100.0) * page_width
        sx2 = (((g2[0] + g2[-1]) / 2.0) / 100.0) * page_width
        c1 = [b for b in narrow if b.x1 <= sx1 + page_width * 0.025]
        c2 = [b for b in narrow if b.x0 >= sx1 - page_width * 0.025 and b.x1 <= sx2 + page_width * 0.025]
        c3 = [b for b in narrow if b.x0 >= sx2 - page_width * 0.025]
        if len(c1) >= 1 and len(c2) >= 1 and len(c3) >= 1:
            return 3, [sx1, sx2], 0.80

    # Check overlapping text blocks as a sign of complex/ambiguous layout
    overlap_pairs = 0
    for i in range(len(blocks)):
        a = (blocks[i].x0, blocks[i].y0, blocks[i].x1, blocks[i].y1)
        for j in range(i + 1, len(blocks)):
            b = (blocks[j].x0, blocks[j].y0, blocks[j].x1, blocks[j].y1)
            if _overlap_area(a, b) > 25.0:
                overlap_pairs += 1
    if overlap_pairs >= 2:
        return 1, [], 0.55

    return 1, [], 0.92


def _order_blocks(
    blocks: list[RawTextBlock],
    page_width: float,
    column_count: int,
    splits: list[float],
) -> tuple[list[tuple[RawTextBlock, int]], float]:
    """Order blocks respecting spanning headers/footers and column bands.

    Returns list of (block, column_index) where column_index = -1 denotes spanning.
    """
    if column_count == 1 or not splits:
        ordered = sorted(blocks, key=lambda b: (round(b.y0, 1), round(b.x0, 1)))
        return [(b, 0) for b in ordered], 1.0

    spanning: list[RawTextBlock] = []
    columned: list[tuple[RawTextBlock, int]] = []
    ambiguous = 0

    for b in blocks:
        width = b.x1 - b.x0
        if width >= 0.58 * page_width:
            spanning.append(b)
            continue
        cx = (b.x0 + b.x1) / 2.0
        col = 0
        for s in splits:
            if cx > s:
                col += 1
        # Check if a narrow block noticeably crosses a split line
        crosses = any(b.x0 < s - page_width * 0.02 and b.x1 > s + page_width * 0.02 for s in splits)
        if crosses:
            ambiguous += 1
            spanning.append(b)
        else:
            columned.append((b, col))

    spanning.sort(key=lambda b: (round(b.y0, 1), round(b.x0, 1)))

    # Partition columned blocks into vertical bands separated by spanning blocks
    ordered_result: list[tuple[RawTextBlock, int]] = []
    remaining = list(columned)
    for sp in spanning:
        before = [(b, c) for (b, c) in remaining if b.y1 <= sp.y0 + 6.0]
        if before:
            before.sort(key=lambda item: (item[1], round(item[0].y0, 1), round(item[0].x0, 1)))
            ordered_result.extend(before)
            before_ids = {id(item[0]) for item in before}
            remaining = [(b, c) for (b, c) in remaining if id(b) not in before_ids]
        ordered_result.append((sp, -1))

    if remaining:
        remaining.sort(key=lambda item: (item[1], round(item[0].y0, 1), round(item[0].x0, 1)))
        ordered_result.extend(remaining)

    penalty = min(0.35, ambiguous * 0.08)
    return ordered_result, max(0.4, 1.0 - penalty)


def extract_layout_evidence(
    document_id: str,
    page_num: int,
    page_dict: dict[str, Any],
    page_width: float,
    page_height: float,
    excluded_table_rects: Optional[list[tuple[float, float, float, float]]] = None,
) -> LayoutResult:
    """Convert a PyMuPDF page text dictionary into layout-ordered EvidenceRecords."""
    raw_blocks = _extract_raw_blocks(page_dict, excluded_rects=excluded_table_rects)
    native_chars = sum(len(b.text) for b in raw_blocks)

    if not raw_blocks:
        return LayoutResult(native_char_count=0)

    median_size = sorted(b.max_font_size for b in raw_blocks)[len(raw_blocks) // 2]
    for b in raw_blocks:
        if median_size > 0 and b.max_font_size >= median_size * 1.18 and len(b.text) <= 140:
            b.is_header_like = True

    col_count, splits, detect_conf = _detect_columns(raw_blocks, page_width)
    ordered, order_conf = _order_blocks(raw_blocks, page_width, col_count, splits)
    confidence = round(min(detect_conf, order_conf), 3)

    records: list[EvidenceRecord] = []
    for idx, (blk, col_idx) in enumerate(ordered, start=1):
        bbox = clamp_norm_bbox(blk.x0, blk.y0, blk.x1, blk.y1, page_width, page_height)
        records.append(
            EvidenceRecord(
                evidence_id=f"p{page_num}-text-{idx}",
                document_id=document_id,
                page=page_num,
                type=EvidenceType.TEXT_BLOCK,
                content=blk.text,
                context={
                    "column": "spanning" if col_idx == -1 else col_idx + 1,
                    "column_count": col_count,
                    "is_heading": blk.is_header_like,
                    "reading_order": idx,
                },
                bbox=bbox,
                extraction_method="native_text",
                is_authoritative=True,
                reading_order=idx,
                confidence=confidence,
            )
        )

    return LayoutResult(
        records=records,
        is_multi_column=col_count > 1,
        column_count=col_count,
        layout_confidence=confidence,
        needs_visual_inspection=confidence < 0.72,
        native_char_count=native_chars,
    )
