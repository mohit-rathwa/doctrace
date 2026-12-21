"""Unit tests for programmatic evidence verification Checks 1-6 and Check 7 integration."""

from __future__ import annotations

from app.reasoning.evidence_validator import validate_evidence
from app.schemas import EvidenceRecord, EvidenceType, ModelEvidenceRef, ModelOperand


def _sample_records() -> dict[str, EvidenceRecord]:
    return {
        "p2-text-1": EvidenceRecord(
            evidence_id="p2-text-1",
            document_id="doc_1",
            page=2,
            type=EvidenceType.TEXT_BLOCK,
            content="In September 2024, Aurelia commissioned its new Pune R&D hub with 68 engineers.",
            bbox=[0.1, 0.1, 0.5, 0.3],
            extraction_method="native_text",
        ),
        "p3-table1-r4-c6": EvidenceRecord(
            evidence_id="p3-table1-r4-c6",
            document_id="doc_1",
            page=3,
            type=EvidenceType.TABLE_CELL,
            content="Quarter: Q4 | Total Revenue > INR lakhs: 89.0 | Unit: INR lakhs",
            context={"cell_value": "89.0"},
            bbox=[0.7, 0.4, 0.9, 0.45],
            extraction_method="native_table",
        ),
        "p4-p5-table-merged-1": EvidenceRecord(
            evidence_id="p4-p5-table-merged-1",
            document_id="doc_1",
            page=4,
            type=EvidenceType.MERGED_TABLE,
            content="Merged table rows across pages 4 and 5: West 64.5, APAC-Remote 20.5",
            context={"pages": [4, 5]},
            extraction_method="native_table_merged",
        ),
        "p6-visual-1": EvidenceRecord(
            evidence_id="p6-visual-1",
            document_id="doc_1",
            page=6,
            type=EvidenceType.VISUAL_REGION,
            content="Figure 1: MRR bar chart",
            bbox=[0.1, 0.1, 0.9, 0.5],
            extraction_method="visual_region",
        ),
        "p6-vdesc-1": EvidenceRecord(
            evidence_id="p6-vdesc-1",
            document_id="doc_1",
            page=6,
            type=EvidenceType.VISUAL_DESCRIPTION,
            content="Bar chart showing Analytics Add-on Q4 at 29.",
            is_authoritative=False,
            extraction_method="visual_description",
        ),
        "foreign-1": EvidenceRecord(
            evidence_id="foreign-1",
            document_id="doc_OTHER",
            page=1,
            type=EvidenceType.TEXT_BLOCK,
            content="Unrelated document secret.",
            extraction_method="native_text",
        ),
    }


def test_valid_text_and_merged_table_citations_pass() -> None:
    lookup = _sample_records()
    report, cited, ops = validate_evidence(
        document_id="doc_1",
        cited_refs=[
            ModelEvidenceRef(evidence_id="p2-text-1", page=2, quote="Pune R&D hub with 68 engineers"),
            ModelEvidenceRef(evidence_id="p4-p5-table-merged-1", page=5, quote="APAC-Remote 20.5"),
        ],
        evidence_lookup=lookup,
        images_attached_pages=set(),
        operands=[ModelOperand(label="Q4", raw_value="89.0", unit="INR lakhs", evidence_id="p3-table1-r4-c6", page=3)],
        claim_check_passed=True,
        claim_check_detail="All claims supported.",
    )
    assert report.all_passed is True
    assert len(cited) == 2
    assert all(c.verified for c in cited)
    assert ops[0].verified_in_evidence is True


def test_fabricated_id_foreign_doc_and_wrong_page_fail() -> None:
    lookup = _sample_records()
    report, cited, _ = validate_evidence(
        document_id="doc_1",
        cited_refs=[
            ModelEvidenceRef(evidence_id="p99-fake", page=99, quote="nope"),
            ModelEvidenceRef(evidence_id="foreign-1", page=1, quote="secret"),
            ModelEvidenceRef(evidence_id="p2-text-1", page=4, quote="Pune R&D hub"),
        ],
        evidence_lookup=lookup,
        images_attached_pages=set(),
    )
    assert report.all_passed is False
    assert "evidence_ids_exist" in report.failed_checks
    assert "evidence_belongs_to_document" in report.failed_checks
    assert "cited_pages_authentic" in report.failed_checks
    assert all(not c.verified for c in cited)


def test_bad_quote_and_unverified_operand_fail() -> None:
    lookup = _sample_records()
    report, _, ops = validate_evidence(
        document_id="doc_1",
        cited_refs=[
            ModelEvidenceRef(evidence_id="p2-text-1", page=2, quote="opened in Berlin with 9999 robots"),
        ],
        evidence_lookup=lookup,
        images_attached_pages=set(),
        operands=[ModelOperand(label="Q4", raw_value="999", unit="INR lakhs", evidence_id="p3-table1-r4-c6", page=3)],
    )
    assert report.all_passed is False
    assert "quotes_match_source" in report.failed_checks
    assert "numerical_operands_verified" in report.failed_checks
    assert ops[0].verified_in_evidence is False


def test_visual_citation_requires_attached_image() -> None:
    lookup = _sample_records()
    # Without image attached -> MUST fail!
    rep_no_img, _, _ = validate_evidence(
        document_id="doc_1",
        cited_refs=[ModelEvidenceRef(evidence_id="p6-visual-1", page=6, description="Q4 bar 29")],
        evidence_lookup=lookup,
        images_attached_pages=set(),
        visual_answer=True,
    )
    assert rep_no_img.all_passed is False
    assert "cited_visuals_provided_to_model" in rep_no_img.failed_checks

    # Non-authoritative visual description alone without image -> MUST fail!
    rep_desc_only, _, _ = validate_evidence(
        document_id="doc_1",
        cited_refs=[ModelEvidenceRef(evidence_id="p6-vdesc-1", page=6, quote="Analytics Add-on Q4 at 29")],
        evidence_lookup=lookup,
        images_attached_pages=set(),
    )
    assert rep_desc_only.all_passed is False
    assert "cited_visuals_provided_to_model" in rep_desc_only.failed_checks

    # With image attached -> PASS!
    rep_with_img, cited, _ = validate_evidence(
        document_id="doc_1",
        cited_refs=[ModelEvidenceRef(evidence_id="p6-visual-1", page=6, description="Q4 bar 29")],
        evidence_lookup=lookup,
        images_attached_pages={6},
        visual_answer=True,
    )
    assert rep_with_img.all_passed is True
    assert cited[0].verified is True


def test_empty_citations_and_claim_check_failure() -> None:
    rep_empty, _, _ = validate_evidence("doc_1", [], _sample_records(), set())
    assert rep_empty.all_passed is False
    assert "non_empty_citations" in rep_empty.failed_checks

    rep_claim, _, _ = validate_evidence(
        "doc_1",
        [ModelEvidenceRef(evidence_id="p2-text-1", page=2, quote="68 engineers")],
        _sample_records(),
        set(),
        claim_check_passed=False,
        claim_check_detail="Answer overstated revenue.",
    )
    assert rep_claim.all_passed is False
    assert "material_claims_supported" in rep_claim.failed_checks
