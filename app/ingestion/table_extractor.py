"""Structured table extraction with merged-cell resolution and cross-page merging.

Generic, document-agnostic heuristics:
- Uses PyMuPDF find_tables() to capture row/column geometry and cell bounding boxes.
- Forward-fills merged horizontal header spans and vertical row-group labels.
- Emits both cell-level EvidenceRecords (with row/column/unit context) and table summaries.
- Detects adjacent-page table continuations and builds linked logical merged tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.ingestion.layout import clamp_norm_bbox
from app.schemas import EvidenceRecord, EvidenceType

_UNIT_PATTERNS = [
    re.compile(r"\(([^)]*(?:inr|usd|eur|gbp|rs\.?|₹|\$|€|lakh|lakhs|crore|crores|million|millions|billion|billions|%|percent|kw|mw|hz|v|a|°c|ms|sec|s|kg|g|units|hours|days)[^)]*)\)", re.IGNORECASE),
    re.compile(r"\b(in\s+(?:inr|usd|eur|gbp)?\s*(?:lakhs?|crores?|millions?|billions?|thousands?))\b", re.IGNORECASE),
    re.compile(r"\b(inr\s*(?:lakhs?|crores?)|usd\s*(?:millions?|billions?)|percent|percentage|%)\b", re.IGNORECASE),
]

_NUMERIC_LIKE_RE = re.compile(r"^[+-]?[$€£₹]?\s*\d[\d,]*(?:\.\d+)?\s*(?:%|x|k|m|b)?$", re.IGNORECASE)
_CAPTION_RE = re.compile(r"^(?:table|schedule|exhibit|appendix)\s+[\w.\-]+[:\-\s].{0,140}$", re.IGNORECASE)


@dataclass
class ExtractedTable:
    page: int
    table_index: int
    bbox_pt: tuple[float, float, float, float]
    bbox_norm: list[float]
    page_height: float
    title: str
    unit_hint: str
    headers: list[str]
    header_row_count: int
    data_rows: list[list[str]]
    col_count: int
    cell_evidence_ids: list[str] = field(default_factory=list)
    summary_evidence_id: str = ""
    records: list[EvidenceRecord] = field(default_factory=list)


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    return " ".join(str(val).replace("\n", " ").split()).strip()


def _is_numeric_like(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    return bool(_NUMERIC_LIKE_RE.match(t))


def _extract_unit_hint(text: str) -> str:
    for pat in _UNIT_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return ""


def _find_nearby_title(
    page_dict: dict[str, Any],
    table_bbox: tuple[float, float, float, float],
) -> str:
    tx0, ty0, tx1, _ = table_bbox
    candidates: list[tuple[float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bx0, by0, bx1, by1 = block.get("bbox", (0, 0, 0, 0))
        # Look up to 75pt above table start, reasonably overlapping horizontally
        if by1 <= ty0 + 4 and (ty0 - by1) <= 75 and bx1 >= tx0 - 40 and bx0 <= tx1 + 40:
            lines = []
            for line in block.get("lines", []):
                txt = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
                if txt:
                    lines.append(txt)
            joined = " ".join(lines).strip()
            if joined and len(joined) <= 180:
                candidates.append((ty0 - by1, joined))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0])
    for _, text in candidates:
        if _CAPTION_RE.match(text):
            return text
    # Fall back to closest short heading-like line above table
    closest = candidates[0][1]
    return closest if len(closest) <= 120 else ""


def _detect_header_rows(raw_rows: list[list[Optional[str]]]) -> int:
    """Detect whether the table has 1 or 2 header rows (handles merged colspan headers)."""
    if len(raw_rows) < 2:
        return 1
    r0 = [_clean_cell(c) for c in raw_rows[0]]
    r1 = [_clean_cell(c) for c in raw_rows[1]]
    if len(raw_rows) >= 3:
        r0_has_none_gap = any(raw_rows[0][i] is None and raw_rows[0][i - 1] is not None for i in range(1, len(raw_rows[0])))
        r1_numeric_ratio = sum(1 for c in r1 if _is_numeric_like(c)) / max(1, sum(1 for c in r1 if c))
        r2 = [_clean_cell(c) for c in raw_rows[2]]
        r2_numeric_ratio = sum(1 for c in r2 if _is_numeric_like(c)) / max(1, sum(1 for c in r2 if c))
        if r0_has_none_gap and r1_numeric_ratio < 0.35 and (r2_numeric_ratio >= 0.25 or r1_numeric_ratio == 0.0):
            return 2
        if raw_rows[1][0] is None and r0[0] != "" and r1_numeric_ratio < 0.25:
            return 2
    return 1


def _resolve_headers(
    raw_rows: list[list[Optional[str]]],
    header_row_count: int,
) -> list[str]:
    col_count = max(len(r) for r in raw_rows)
    expanded_rows: list[list[str]] = []
    for hr in range(header_row_count):
        row = list(raw_rows[hr]) + [None] * (col_count - len(raw_rows[hr]))
        filled: list[str] = []
        last_val = ""
        for val in row:
            cleaned = _clean_cell(val)
            if cleaned:
                last_val = cleaned
                filled.append(cleaned)
            elif val is None and last_val:
                filled.append(last_val)
            else:
                filled.append("")
        expanded_rows.append(filled)

    headers: list[str] = []
    for c in range(col_count):
        parts: list[str] = []
        for hr in range(header_row_count):
            part = expanded_rows[hr][c]
            if part and (not parts or part.lower() != parts[-1].lower()):
                parts.append(part)
        label = " > ".join(parts) if parts else f"Column {c + 1}"
        headers.append(label)
    return headers


def _resolve_data_rows(
    raw_rows: list[list[Optional[str]]],
    header_row_count: int,
    col_count: int,
) -> tuple[list[list[str]], list[tuple[int, int]]]:
    """Forward-fill vertical rowspan merges in the first column when unambiguous."""
    data_rows: list[list[str]] = []
    merged_markers: list[tuple[int, int]] = []
    prev_first_col = ""
    for r_idx, raw_r in enumerate(raw_rows[header_row_count:]):
        padded = list(raw_r) + [""] * (col_count - len(raw_r))
        cleaned = [_clean_cell(v) for v in padded]
        if not any(cleaned):
            continue
        # Only forward-fill col 0 if cell is explicitly None (PyMuPDF merged cell) and other cells have data
        if raw_r and raw_r[0] is None and prev_first_col and any(cleaned[1:]):
            cleaned[0] = prev_first_col
            merged_markers.append((r_idx, 0))
        elif cleaned[0]:
            prev_first_col = cleaned[0]
        data_rows.append(cleaned)
    return data_rows, merged_markers


def _to_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    if not headers:
        return ""
    header_line = "| " + " | ".join(h.replace("|", "/") for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join((c if c else "-").replace("|", "/") for c in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _get_cell_bbox_norm(
    tab: Any,
    row_idx: int,
    col_idx: int,
    page_width: float,
    page_height: float,
    fallback_bbox_norm: list[float],
) -> list[float]:
    try:
        tab_rows = getattr(tab, "rows", None)
        if tab_rows and row_idx < len(tab_rows):
            cells = getattr(tab_rows[row_idx], "cells", None)
            if cells and col_idx < len(cells) and cells[col_idx] is not None:
                cx0, cy0, cx1, cy1 = cells[col_idx]
                return clamp_norm_bbox(cx0, cy0, cx1, cy1, page_width, page_height)
    except Exception:
        pass
    return fallback_bbox_norm


def _looks_like_continuation_without_header(raw_rows: list[list[Optional[str]]]) -> bool:
    if not raw_rows:
        return False
    first = [_clean_cell(c) for c in raw_rows[0]]
    non_empty = [c for c in first if c]
    if not non_empty:
        return False
    # If the first row contains numeric values (e.g. "South", "14.2", "19.1"), likely a continuation
    return any(_is_numeric_like(c) for c in non_empty[1:])


def _header_similarity(h1: list[str], h2: list[str]) -> float:
    if len(h1) != len(h2) or not h1:
        return 0.0
    matches = 0
    for a, b in zip(h1, h2):
        na = re.sub(r"\W+", " ", a.lower()).strip()
        nb = re.sub(r"\W+", " ", b.lower()).strip()
        if na == nb:
            matches += 1
        elif na and nb and (na in nb or nb in na):
            matches += 0.75
    return matches / len(h1)


def extract_page_tables(
    document_id: str,
    page: Any,
    page_num: int,
    page_dict: dict[str, Any],
    base_reading_order: int = 100,
) -> tuple[list[ExtractedTable], list[tuple[float, float, float, float]]]:
    """Extract all structured tables from a PyMuPDF page."""
    tables: list[ExtractedTable] = []
    table_rects: list[tuple[float, float, float, float]] = []
    page_w = float(page.rect.width)
    page_h = float(page.rect.height)

    try:
        found = page.find_tables()
    except Exception:
        return [], []

    found_tables = getattr(found, "tables", []) or []
    for t_idx, tab in enumerate(found_tables, start=1):
        try:
            raw_rows = tab.extract()
        except Exception:
            continue
        if not raw_rows or len(raw_rows) < 2:
            continue
        col_count = max(len(r) for r in raw_rows)
        if col_count < 2:
            continue

        # Filter false-positive single-box border tables with very few populated cells
        populated = sum(1 for r in raw_rows for c in r if _clean_cell(c))
        if populated < 4:
            continue

        tx0, ty0, tx1, ty1 = [float(v) for v in tab.bbox]
        bbox_norm = clamp_norm_bbox(tx0, ty0, tx1, ty1, page_w, page_h)
        title = _find_nearby_title(page_dict, (tx0, ty0, tx1, ty1))

        header_row_count = _detect_header_rows(raw_rows)
        headers = _resolve_headers(raw_rows, header_row_count)
        data_rows, merged_markers = _resolve_data_rows(raw_rows, header_row_count, col_count)
        if not data_rows:
            continue

        unit_hint = _extract_unit_hint(title) or _extract_unit_hint(" ".join(headers))
        table_rects.append((tx0, ty0, tx1, ty1))

        summary_eid = f"p{page_num}-table{t_idx}-summary"
        md = _to_markdown_table(headers, data_rows)
        contextual_lines = []
        if title:
            contextual_lines.append(f"Table: {title}")
        if unit_hint:
            contextual_lines.append(f"Unit hint: {unit_hint}")
        contextual_lines.append(md)
        summary_content = "\n".join(contextual_lines).strip()

        extracted = ExtractedTable(
            page=page_num,
            table_index=t_idx,
            bbox_pt=(tx0, ty0, tx1, ty1),
            bbox_norm=bbox_norm,
            page_height=page_h,
            title=title,
            unit_hint=unit_hint,
            headers=headers,
            header_row_count=header_row_count,
            data_rows=data_rows,
            col_count=col_count,
            summary_evidence_id=summary_eid,
        )

        # Keep raw_rows reference on object context via attribute for continuation re-interpretation
        setattr(extracted, "_raw_rows", raw_rows)

        summary_rec = EvidenceRecord(
            evidence_id=summary_eid,
            document_id=document_id,
            page=page_num,
            type=EvidenceType.TABLE_SUMMARY,
            content=summary_content,
            context={
                "table_index": t_idx,
                "table_title": title,
                "headers": headers,
                "row_count": len(data_rows),
                "col_count": col_count,
                "unit": unit_hint,
                "header_row_count": header_row_count,
            },
            bbox=bbox_norm,
            extraction_method="native_table",
            is_authoritative=True,
            reading_order=base_reading_order + t_idx * 1000,
            confidence=0.92,
        )
        extracted.records.append(summary_rec)

        merged_set = set(merged_markers)
        for r_idx, row in enumerate(data_rows, start=1):
            row_header = row[0] if row else f"Row {r_idx}"
            for c_idx, val in enumerate(row, start=1):
                if not val:
                    continue
                col_header = headers[c_idx - 1]
                cell_eid = f"p{page_num}-table{t_idx}-r{r_idx}-c{c_idx}"
                col_unit = _extract_unit_hint(col_header) or unit_hint
                parts = [f"{headers[0]}: {row_header}"] if c_idx > 1 and row_header else []
                parts.append(f"{col_header}: {val}")
                if col_unit and col_unit.lower() not in val.lower():
                    parts.append(f"Unit: {col_unit}")
                cell_bbox = _get_cell_bbox_norm(
                    tab,
                    r_idx - 1 + header_row_count,
                    c_idx - 1,
                    page_w,
                    page_h,
                    bbox_norm,
                )
                extracted.records.append(
                    EvidenceRecord(
                        evidence_id=cell_eid,
                        document_id=document_id,
                        page=page_num,
                        type=EvidenceType.TABLE_CELL,
                        content=" | ".join(parts),
                        context={
                            "table_index": t_idx,
                            "table_title": title,
                            "row_index": r_idx,
                            "col_index": c_idx,
                            "row_header": row_header,
                            "column_header": col_header,
                            "cell_value": val,
                            "unit": col_unit,
                            "merged_forward_fill": (r_idx - 1, c_idx - 1) in merged_set,
                        },
                        bbox=cell_bbox,
                        extraction_method="native_table",
                        is_authoritative=True,
                        reading_order=base_reading_order + t_idx * 1000 + r_idx * 20 + c_idx,
                        confidence=0.92,
                    )
                )
                extracted.cell_evidence_ids.append(cell_eid)

        tables.append(extracted)

    return tables, table_rects


def detect_and_merge_cross_page_tables(
    document_id: str,
    tables_by_page: dict[int, list[ExtractedTable]],
) -> list[EvidenceRecord]:
    """Link adjacent-page table continuations and emit logical MERGED_TABLE records.

    Underlying page-specific TABLE_CELL and TABLE_SUMMARY records remain intact.
    """
    merged_records: list[EvidenceRecord] = []
    sorted_pages = sorted(tables_by_page.keys())
    visited: set[tuple[int, int]] = set()
    chain_idx = 0

    for page_num in sorted_pages:
        page_tables = tables_by_page.get(page_num, [])
        if not page_tables:
            continue
        last_tab = page_tables[-1]
        if (last_tab.page, last_tab.table_index) in visited:
            continue

        # Follow continuation chain across consecutive pages
        chain: list[ExtractedTable] = [last_tab]
        curr = last_tab
        while True:
            next_page = curr.page + 1
            next_tables = tables_by_page.get(next_page, [])
            if not next_tables:
                break
            cand = next_tables[0]
            if (cand.page, cand.table_index) in visited:
                break
            if cand.col_count != curr.col_count:
                break

            # Geometry check: candidate near top half, current reaches lower half (relaxed for short tables)
            curr_bottom_norm = curr.bbox_norm[3]
            cand_top_norm = cand.bbox_norm[1]
            title_says_cont = "continued" in cand.title.lower() or "cont." in cand.title.lower()
            sim = _header_similarity(curr.headers, cand.headers)
            raw_cand = getattr(cand, "_raw_rows", [])
            headerless_cont = _looks_like_continuation_without_header(raw_cand) and cand_top_norm < 0.35

            is_cont = False
            if title_says_cont:
                is_cont = True
            elif sim >= 0.70 and (curr_bottom_norm >= 0.50 or cand_top_norm <= 0.35):
                is_cont = True
            elif headerless_cont and curr_bottom_norm >= 0.55:
                is_cont = True

            if not is_cont:
                break

            # If headerless continuation, recover its first row as actual data row!
            if headerless_cont and sim < 0.70 and raw_cand:
                first_row = [_clean_cell(c) for c in raw_cand[0]]
                if first_row and any(first_row):
                    cand.data_rows = [first_row, *cand.data_rows]
                    cand.headers = list(curr.headers)

            chain.append(cand)
            curr = cand

        if len(chain) < 2:
            continue

        chain_idx += 1
        pages_in_chain = [t.page for t in chain]
        for t in chain:
            visited.add((t.page, t.table_index))

        combined_rows: list[list[str]] = []
        source_ids: list[str] = []
        for idx, t in enumerate(chain):
            source_ids.append(t.summary_evidence_id)
            source_ids.extend(t.cell_evidence_ids)
            combined_rows.extend(t.data_rows)
            # Annotate individual table summary contexts with continuation pointers
            for rec in t.records:
                if rec.type == EvidenceType.TABLE_SUMMARY:
                    if idx > 0:
                        rec.context["continuation_of"] = chain[idx - 1].summary_evidence_id
                        rec.context["continuation_from_page"] = chain[idx - 1].page
                    if idx < len(chain) - 1:
                        rec.context["continued_on_page"] = chain[idx + 1].page
                        rec.context["continued_by"] = chain[idx + 1].summary_evidence_id

        title = chain[0].title or f"Cross-page Table (Pages {pages_in_chain[0]}-{pages_in_chain[-1]})"
        unit = chain[0].unit_hint or next((t.unit_hint for t in chain if t.unit_hint), "")
        md = _to_markdown_table(chain[0].headers, combined_rows)
        lines = [f"Merged Cross-Page Table (Pages {pages_in_chain}): {title}"]
        if unit:
            lines.append(f"Unit hint: {unit}")
        lines.append(md)

        merged_id = f"p{pages_in_chain[0]}-p{pages_in_chain[-1]}-table-merged-{chain_idx}"
        merged_records.append(
            EvidenceRecord(
                evidence_id=merged_id,
                document_id=document_id,
                page=pages_in_chain[0],
                type=EvidenceType.MERGED_TABLE,
                content="\n".join(lines).strip(),
                context={
                    "pages": pages_in_chain,
                    "table_title": title,
                    "headers": chain[0].headers,
                    "row_count": len(combined_rows),
                    "col_count": chain[0].col_count,
                    "unit": unit,
                },
                bbox=chain[0].bbox_norm,
                extraction_method="native_table_merged",
                is_authoritative=True,
                reading_order=9000 + chain_idx,
                confidence=0.88,
                source_evidence_ids=source_ids,
            )
        )

    return merged_records
