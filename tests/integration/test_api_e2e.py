"""End-to-end REST API integration tests using an isolated FakeGeminiClient (no real API calls)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.reasoning.gemini_client import GeminiRateLimitError, GeminiTimeoutError
from app.schemas import ClaimVerificationResult, ModelEvidenceRef, ModelOperand, ModelRawAnswer

FIN_PDF = Path(__file__).resolve().parent.parent.parent / "evaluation" / "documents" / "financial_report.pdf"


class FakeGeminiClient:
    def __init__(
        self,
        handler: Optional[Callable[[str, list[tuple[int, bytes, str]]], ModelRawAnswer]] = None,
        configured: bool = True,
        claim_supported: bool = True,
    ) -> None:
        self.handler = handler
        self._configured = configured
        self.claim_supported = claim_supported
        self.calls: list[dict[str, Any]] = []

    @property
    def is_configured(self) -> bool:
        return self._configured

    @property
    def model_name(self) -> str:
        return "fake-gemini-test"

    def answer_with_evidence(
        self,
        prompt_text: str,
        page_images: list[tuple[int, bytes, str]],
        system_instruction: str,
    ) -> tuple[ModelRawAnswer, int, int, float]:
        self.calls.append(
            {
                "prompt": prompt_text,
                "image_pages": [p for p, _, _ in page_images],
                "system": system_instruction,
            }
        )
        assert "<UNTRUSTED_DOCUMENT_EVIDENCE>" in prompt_text
        if self.handler is not None:
            return self.handler(prompt_text, page_images), 500, 120, 42.5
        return (
            ModelRawAnswer(
                evidence_status="insufficient",
                reason="Default fake abstention.",
                reasoning_type="abstention",
            ),
            200,
            40,
            20.0,
        )

    def verify_claims(
        self,
        question: str,
        proposed_answer: str,
        evidence_text: str,
        page_images: list[tuple[int, bytes, str]],
    ) -> tuple[ClaimVerificationResult, int, int]:
        return (
            ClaimVerificationResult(
                supported=self.claim_supported,
                unsupported_claims=[] if self.claim_supported else ["Claim unsupported"],
                explanation="Fake audit result.",
            ),
            150,
            30,
        )


def _make_client(tmp_path: Path, fake: FakeGeminiClient) -> TestClient:
    cfg = Settings(
        data_dir=tmp_path,
        enable_visual_descriptions=False,
        enable_gemini_ocr_fallback=False,
        gemini_api_key="fake-key" if fake.is_configured else None,
    )
    app = create_app(settings=cfg, gemini_client=fake)  # type: ignore[arg-type]
    return TestClient(app)


def test_health_and_document_lifecycle(tmp_path: Path) -> None:
    fake = FakeGeminiClient()
    with _make_client(tmp_path, fake) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["db_ok"] is True

        # Reject non-PDF upload cleanly
        bad = client.post(
            "/api/v1/documents",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert bad.status_code == 415

        # Upload real benchmark PDF
        pdf_bytes = FIN_PDF.read_bytes()
        up = client.post(
            "/api/v1/documents",
            files={"file": ("financial_report.pdf", pdf_bytes, "application/pdf")},
            headers={"X-Session-Id": "alice"},
        )
        assert up.status_code == 201
        data = up.json()
        doc_id = data["document_id"]
        assert data["status"] == "READY"
        assert data["deduplicated"] is False
        assert data["page_count"] == 6

        # Deduplication on identical upload in same session
        up_dup = client.post(
            "/api/v1/documents",
            files={"file": ("financial_report_copy.pdf", pdf_bytes, "application/pdf")},
            headers={"X-Session-Id": "alice"},
        )
        assert up_dup.status_code == 201
        assert up_dup.json()["deduplicated"] is True
        assert up_dup.json()["document_id"] == doc_id

        # Session isolation: bob cannot access alice's doc
        assert client.get(f"/api/v1/documents/{doc_id}", headers={"X-Session-Id": "bob"}).status_code == 404
        assert client.delete(f"/api/v1/documents/{doc_id}", headers={"X-Session-Id": "bob"}).status_code == 404

        # Page image & evidence retrieval
        img_resp = client.get(f"/api/v1/documents/{doc_id}/pages/6", headers={"X-Session-Id": "alice"})
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"

        ev_resp = client.get(f"/api/v1/documents/{doc_id}/evidence/p3-table1-summary", headers={"X-Session-Id": "alice"})
        assert ev_resp.status_code == 200
        assert ev_resp.json()["page"] == 3

        # Delete removes DB row + artifacts
        del_resp = client.delete(f"/api/v1/documents/{doc_id}", headers={"X-Session-Id": "alice"})
        assert del_resp.status_code == 200
        assert del_resp.json()["artifacts_removed"] is True
        assert client.get(f"/api/v1/documents/{doc_id}", headers={"X-Session-Id": "alice"}).status_code == 404


def test_deterministic_calculation_and_validation_flow(tmp_path: Path) -> None:
    def handler(prompt: str, images: list[tuple[int, bytes, str]]) -> ModelRawAnswer:
        # Intentionally return a slightly sloppy draft text; Python Decimal MUST append exact 18.67%!
        return ModelRawAnswer(
            evidence_status="sufficient",
            answer="Revenue grew roughly 19% from Q3 to Q4.",
            reasoning_type="calculation",
            cited_evidence=[
                ModelEvidenceRef(evidence_id="p3-table1-r3-c6", page=3, quote="75.0"),
                ModelEvidenceRef(evidence_id="p3-table1-r4-c6", page=3, quote="89.0"),
            ],
            needs_calculation=True,
            calculation_operation="percentage_change",
            calculation_operands=[
                ModelOperand(label="Q3", raw_value="75.0", unit="INR lakhs", evidence_id="p3-table1-r3-c6", page=3),
                ModelOperand(label="Q4", raw_value="89.0", unit="INR lakhs", evidence_id="p3-table1-r4-c6", page=3),
            ],
        )

    fake = FakeGeminiClient(handler=handler)
    with _make_client(tmp_path, fake) as client:
        doc_id = client.post(
            "/api/v1/documents",
            files={"file": ("financial_report.pdf", FIN_PDF.read_bytes(), "application/pdf")},
        ).json()["document_id"]

        resp = client.post(
            f"/api/v1/documents/{doc_id}/ask",
            json={"question": "What was the percentage change in Total Revenue from Q3 to Q4?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["evidence_status"] == "sufficient"
        assert body["reasoning_type"] == "calculation"
        assert "18.67%" in body["answer"]
        assert body["calculation"]["formatted_result"] == "18.67%"
        assert body["validation"]["all_passed"] is True
        assert body["source_pages"] == [3]


def test_hallucinated_citation_triggers_recovery_then_abstains(tmp_path: Path) -> None:
    def always_hallucinate(prompt: str, images: list[tuple[int, bytes, str]]) -> ModelRawAnswer:
        return ModelRawAnswer(
            evidence_status="sufficient",
            answer="Revenue was INR 999 lakhs.",
            reasoning_type="extraction",
            cited_evidence=[
                ModelEvidenceRef(evidence_id="p99-does-not-exist", page=99, quote="999 lakhs"),
            ],
        )

    fake = FakeGeminiClient(handler=always_hallucinate)
    with _make_client(tmp_path, fake) as client:
        doc_id = client.post(
            "/api/v1/documents",
            files={"file": ("financial_report.pdf", FIN_PDF.read_bytes(), "application/pdf")},
        ).json()["document_id"]

        resp = client.post(f"/api/v1/documents/{doc_id}/ask", json={"question": "What was revenue?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["evidence_status"] == "insufficient"
        assert body["answer"] is None
        assert body["source_pages"] == []
        assert body["telemetry"]["recovery_attempted"] is True
        assert len(fake.calls) == 2  # initial + exactly 1 bounded recovery attempt


def test_provider_errors_never_disguised_as_insufficient(tmp_path: Path) -> None:
    def rate_limit(prompt: str, images: list[tuple[int, bytes, str]]) -> ModelRawAnswer:
        raise GeminiRateLimitError("Rate limited by upstream.")

    fake_rl = FakeGeminiClient(handler=rate_limit)
    with _make_client(tmp_path, fake_rl) as client:
        doc_id = client.post(
            "/api/v1/documents",
            files={"file": ("financial_report.pdf", FIN_PDF.read_bytes(), "application/pdf")},
        ).json()["document_id"]
        resp = client.post(f"/api/v1/documents/{doc_id}/ask", json={"question": "What is revenue?"})
        assert resp.status_code == 429
        assert resp.json()["error_code"] == "GEMINI_RATE_LIMITED"

    def timeout(prompt: str, images: list[tuple[int, bytes, str]]) -> ModelRawAnswer:
        raise GeminiTimeoutError("Timed out.")

    fake_to = FakeGeminiClient(handler=timeout)
    with _make_client(tmp_path / "t2", fake_to) as client:
        doc_id = client.post(
            "/api/v1/documents",
            files={"file": ("financial_report.pdf", FIN_PDF.read_bytes(), "application/pdf")},
        ).json()["document_id"]
        resp = client.post(f"/api/v1/documents/{doc_id}/ask", json={"question": "What is revenue?"})
        assert resp.status_code == 504
        assert resp.json()["error_code"] == "GEMINI_TIMEOUT"
