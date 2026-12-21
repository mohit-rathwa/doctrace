"""Programmatic evidence verification (Checks 1-6) and Check 7 claim-support hook."""

from __future__ import annotations

import re
from typing import Optional

from app.reasoning.calculator import parse_decimal
from app.schemas import (
    CalculationOperand,
    CitedEvidence,
    EvidenceRecord,
    EvidenceType,
    ModelEvidenceRef,
    ModelOperand,
    ValidationCheck,
    ValidationReport,
)

_NORM_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _norm_text(s: str) -> str:
    return _NORM_WS_RE.sub(" ", s.lower()).strip()


def _quote_match_score(quote: str, source_content: str) -> float:
    """Measure how faithfully a quote appears inside stored evidence content."""
    nq = _norm_text(quote)
    ns = _norm_text(source_content)
    if not nq:
        return 1.0
    if nq in ns:
        return 1.0
    # Strip punctuation and re-check exact substring (helps table pipes / OCR line breaks)
    pq = re.sub(r"[^a-z0-9\s]", "", nq)
    ps = re.sub(r"[^a-z0-9\s]", "", ns)
    if pq and pq in ps:
        return 0.96
    # Token overlap fallback for minor OCR spacing/punctuation differences
    q_words = _WORD_RE.findall(nq)
    s_words = set(_WORD_RE.findall(ns))
    if not q_words:
        return 0.0
    matched = sum(1 for w in q_words if w in s_words)
    return round(matched / len(q_words), 3)


def _operand_in_evidence(operand_raw: str, rec: EvidenceRecord) -> bool:
    """Verify an operand's numeric value actually appears in the cited evidence record."""
    haystack = rec.content + " " + str(rec.context.get("cell_value", ""))
    try:
        target = parse_decimal(operand_raw)
    except Exception:
        return False

    # Extract all numeric tokens from evidence content
    for m in re.finditer(r"[+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?", haystack):
        try:
            cand = parse_decimal(m.group(0))
            if cand == target:
                return True
        except Exception:
            continue
    return False


def validate_evidence(
    document_id: str,
    cited_refs: list[ModelEvidenceRef],
    evidence_lookup: dict[str, EvidenceRecord],
    images_attached_pages: set[int],
    operands: Optional[list[ModelOperand]] = None,
    visual_answer: bool = False,
    claim_check_passed: Optional[bool] = None,
    claim_check_detail: str = "",
) -> tuple[ValidationReport, list[CitedEvidence], list[CalculationOperand]]:
    """Run Checks 1-6 programmatically and fold in optional Check 7 result."""
    checks: list[ValidationCheck] = []
    verified_citations: list[CitedEvidence] = []
    verified_operands: list[CalculationOperand] = []

    if not cited_refs:
        checks.append(
            ValidationCheck(
                name="non_empty_citations",
                passed=False,
                detail="No supporting evidence references were cited.",
            )
        )
        return (
            ValidationReport(
                all_passed=False,
                checks=checks,
                failed_checks=["non_empty_citations"],
                recovery_recommended=True,
            ),
            [],
            [],
        )

    c1_exists_ok = True
    c1_missing: list[str] = []
    c2_doc_ok = True
    c2_bad_docs: list[str] = []
    c3_page_ok = True
    c3_bad_pages: list[str] = []
    c4_quote_ok = True
    c4_weak: list[str] = []
    c6_visual_ok = True
    c6_unseen: list[str] = []

    seen_ids: set[str] = set()
    for ref in cited_refs:
        if ref.evidence_id in seen_ids:
            continue
        seen_ids.add(ref.evidence_id)

        rec = evidence_lookup.get(ref.evidence_id)
        if rec is None:
            c1_exists_ok = False
            c1_missing.append(ref.evidence_id)
            verified_citations.append(
                CitedEvidence(
                    evidence_id=ref.evidence_id,
                    page=ref.page,
                    type="unknown",
                    quote=ref.quote or None,
                    description=ref.description or None,
                    verified=False,
                )
            )
            continue

        if rec.document_id != document_id:
            c2_doc_ok = False
            c2_bad_docs.append(ref.evidence_id)

        # For MERGED_TABLE, any page inside context['pages'] is genuine!
        valid_pages = {rec.page}
        if rec.type == EvidenceType.MERGED_TABLE:
            for mp in rec.context.get("pages", []):
                if isinstance(mp, int):
                    valid_pages.add(mp)
        if ref.page not in valid_pages:
            c3_page_ok = False
            c3_bad_pages.append(f"{ref.evidence_id}:claimed={ref.page},actual={sorted(valid_pages)}")

        # Check 4: quote matching (skip strict text match for pure visual regions/page images)
        is_visual_anchor = rec.type in {
            EvidenceType.VISUAL_REGION,
            EvidenceType.PAGE_IMAGE,
            EvidenceType.VISUAL_DESCRIPTION,
        }
        q_score = 1.0
        if not is_visual_anchor and ref.quote.strip():
            q_score = _quote_match_score(ref.quote, rec.content)
            if q_score < 0.70:
                c4_quote_ok = False
                c4_weak.append(f"{ref.evidence_id}:{q_score}")

        # Check 6: if citing a visual region, page image, or visual description,
        # the actual rendered page image MUST have been supplied to the model!
        if is_visual_anchor:
            if rec.page not in images_attached_pages:
                c6_visual_ok = False
                c6_unseen.append(f"{ref.evidence_id}(p{rec.page})")

        citation_ok = (
            rec.document_id == document_id
            and ref.page in valid_pages
            and (is_visual_anchor or q_score >= 0.70)
            and (not is_visual_anchor or rec.page in images_attached_pages)
        )
        # Non-authoritative visual descriptions alone cannot pass without attached image
        if rec.type == EvidenceType.VISUAL_DESCRIPTION and rec.page not in images_attached_pages:
            citation_ok = False

        verified_citations.append(
            CitedEvidence(
                evidence_id=rec.evidence_id,
                page=rec.page,
                type=rec.type.value,
                quote=ref.quote or None,
                description=ref.description or (rec.content[:220] if not ref.quote else None),
                bbox=rec.bbox,
                extraction_method=rec.extraction_method,
                verified=citation_ok,
                quote_match_score=q_score if not is_visual_anchor else None,
            )
        )

    # If the model claims a visual answer, ensure at least one cited page had its image supplied
    if visual_answer and not any(c.page in images_attached_pages for c in verified_citations):
        c6_visual_ok = False
        c6_unseen.append("visual_answer_without_page_image")

    checks.append(
        ValidationCheck(
            name="evidence_ids_exist",
            passed=c1_exists_ok,
            detail="All cited IDs exist." if c1_exists_ok else f"Missing IDs: {c1_missing}",
        )
    )
    checks.append(
        ValidationCheck(
            name="evidence_belongs_to_document",
            passed=c2_doc_ok,
            detail="All citations match requested document." if c2_doc_ok else f"Foreign IDs: {c2_bad_docs}",
        )
    )
    checks.append(
        ValidationCheck(
            name="cited_pages_authentic",
            passed=c3_page_ok,
            detail="All page numbers match evidence records." if c3_page_ok else f"Page mismatch: {c3_bad_pages}",
        )
    )
    checks.append(
        ValidationCheck(
            name="quotes_match_source",
            passed=c4_quote_ok,
            detail="Quoted snippets match stored source content." if c4_quote_ok else f"Low quote match: {c4_weak}",
        )
    )

    # Check 5: numerical operands match referenced evidence
    c5_operands_ok = True
    c5_failures: list[str] = []
    for op in operands or []:
        rec = evidence_lookup.get(op.evidence_id)
        if rec is None or rec.document_id != document_id:
            c5_operands_ok = False
            c5_failures.append(f"{op.label}:missing_evidence({op.evidence_id})")
            verified_operands.append(
                CalculationOperand(
                    label=op.label,
                    raw_value=op.raw_value,
                    unit=op.unit or None,
                    evidence_id=op.evidence_id,
                    page=op.page,
                    verified_in_evidence=False,
                )
            )
            continue
        # Visual operands from charts/diagrams cannot be matched via native text if the chart is raster/vector;
        # allow them ONLY when the page image was actually attached to the model!
        if rec.type in {EvidenceType.VISUAL_REGION, EvidenceType.PAGE_IMAGE}:
            ok = rec.page in images_attached_pages
            note = "unseen_visual"
        else:
            ok = _operand_in_evidence(op.raw_value, rec)
            note = f"value_not_found({op.raw_value})"
        if not ok:
            c5_operands_ok = False
            c5_failures.append(f"{op.label}:{note}")
        verified_operands.append(
            CalculationOperand(
                label=op.label,
                raw_value=op.raw_value,
                unit=op.unit or None,
                evidence_id=op.evidence_id,
                page=op.page,
                verified_in_evidence=ok,
            )
        )

    checks.append(
        ValidationCheck(
            name="numerical_operands_verified",
            passed=c5_operands_ok,
            detail=(
                "All numerical operands verified against source evidence."
                if (c5_operands_ok and operands)
                else ("No calculation operands to verify." if not operands else f"Unverified operands: {c5_failures}")
            ),
        )
    )
    checks.append(
        ValidationCheck(
            name="cited_visuals_provided_to_model",
            passed=c6_visual_ok,
            detail=(
                "All cited visual regions had page images supplied."
                if c6_visual_ok
                else f"Visual regions cited without image input: {c6_unseen}"
            ),
        )
    )

    if claim_check_passed is not None:
        checks.append(
            ValidationCheck(
                name="material_claims_supported",
                passed=claim_check_passed,
                detail=claim_check_detail or ("Supported." if claim_check_passed else "Unsupported material claim detected."),
            )
        )

    failed = [c.name for c in checks if not c.passed]
    return (
        ValidationReport(
            all_passed=len(failed) == 0,
            checks=checks,
            failed_checks=failed,
            recovery_recommended=bool(failed),
        ),
        verified_citations,
        verified_operands,
    )
