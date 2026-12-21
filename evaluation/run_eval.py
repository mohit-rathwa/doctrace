"""Reproducible benchmark runner comparing Direct PDF, Text RAG, and DocTrace (+ ablations).

Never fabricates metrics: requires a valid GEMINI_API_KEY in .env/environment to populate results.json.

Usage:
  python -m evaluation.run_eval
  python -m evaluation.run_eval --systems direct_pdf text_rag doctrace doctrace_no_visual doctrace_no_calc
  python -m evaluation.run_eval --limit 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings
from app.ingestion.pipeline import IngestionPipeline
from app.observability import new_request_id
from app.reasoning.answer_engine import AnswerEngine
from app.reasoning.gemini_client import GeminiClient
from app.retrieval.retriever import HybridRetriever
from app.schemas import AskRequest, DocumentStatus
from app.storage.artifacts import ArtifactStore
from app.storage.database import Database
from evaluation.baselines import (
    BaselineResult,
    build_text_rag_chunks,
    doctrace_response_to_result,
    run_baseline_direct_pdf,
    run_baseline_text_rag,
)

EVAL_DIR = Path(__file__).resolve().parent
DOCS_DIR = EVAL_DIR / "documents"
QUESTIONS_PATH = EVAL_DIR / "questions.json"
RESULTS_PATH = EVAL_DIR / "results.json"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def score_prediction(q: dict[str, Any], res: BaselineResult) -> dict[str, Any]:
    """Transparent deterministic rubric matching expected status, facts, and source pages."""
    exp_status = q["expected_status"]
    exp_pages = set(q.get("expected_pages", []))
    ans_low = (res.answer or "").lower()

    if exp_status in {"insufficient", "ambiguous"}:
        # Accept either exact expected status or safe abstention (insufficient) for ambiguous
        abstained_ok = res.evidence_status in {"insufficient", "ambiguous"}
        exact_status = res.evidence_status == exp_status
        hallucinated = res.evidence_status == "sufficient"
        return {
            "passed": abstained_ok,
            "exact_status": exact_status,
            "evidence_correct": abstained_ok,
            "retrieval_recall": None,
            "hallucinated": hallucinated,
            "is_abstention_case": True,
        }

    # Answerable case
    if res.evidence_status != "sufficient" or not res.answer:
        recall = (
            len(exp_pages & set(res.pages_retrieved)) / len(exp_pages)
            if exp_pages
            else 1.0
        )
        return {
            "passed": False,
            "exact_status": False,
            "evidence_correct": False,
            "retrieval_recall": round(recall, 3),
            "hallucinated": False,
            "is_abstention_case": False,
        }

    must_all = q.get("must_contain_all", [])
    must_any = q.get("must_contain_any", [])
    all_ok = all(tok.lower() in ans_low for tok in must_all) if must_all else True
    any_ok = any(tok.lower() in ans_low for tok in must_any) if must_any else True
    answer_ok = all_ok and any_ok

    cited_pages = set(res.source_pages)
    evidence_ok = exp_pages.issubset(cited_pages) if exp_pages else True
    recall = len(exp_pages & set(res.pages_retrieved)) / len(exp_pages) if exp_pages else 1.0

    return {
        "passed": answer_ok,
        "exact_status": True,
        "evidence_correct": evidence_ok,
        "retrieval_recall": round(recall, 3),
        "hallucinated": (not answer_ok) or (not evidence_ok),
        "is_abstention_case": False,
    }


def summarize_system(
    rows: list[dict[str, Any]],
    ingestion_time_ms: float,
    ingestion_cost_usd: float,
    amortize_over: int = 10,
) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {}
    answer_pass = sum(1 for r in rows if r["score"]["passed"])
    ev_pass = sum(1 for r in rows if r["score"]["evidence_correct"])
    recalls = [r["score"]["retrieval_recall"] for r in rows if r["score"]["retrieval_recall"] is not None]

    num_rows = [r for r in rows if r["category"] == "numerical_reasoning"]
    num_acc = (sum(1 for r in num_rows if r["score"]["passed"]) / len(num_rows)) if num_rows else None

    abstain_preds = [r for r in rows if r["result"]["evidence_status"] in {"insufficient", "ambiguous"}]
    abstain_true = [r for r in abstain_preds if r["score"]["is_abstention_case"]]
    abstention_precision = (len(abstain_true) / len(abstain_preds)) if abstain_preds else None

    hallucinations = sum(1 for r in rows if r["score"]["hallucinated"])
    latencies = [r["result"]["latency_ms"] for r in rows]
    costs = [r["result"]["estimated_cost_usd"] for r in rows]
    avg_q_cost = sum(costs) / total
    num_docs = max(1, len({r["document"] for r in rows}))

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rows}):
        crows = [r for r in rows if r["category"] == cat]
        by_category[cat] = {
            "total": len(crows),
            "passed": sum(1 for r in crows if r["score"]["passed"]),
            "accuracy": round(sum(1 for r in crows if r["score"]["passed"]) / len(crows), 3),
        }

    return {
        "total_questions": total,
        "answer_accuracy": round(answer_pass / total, 4),
        "evidence_accuracy": round(ev_pass / total, 4),
        "retrieval_recall": round(statistics.mean(recalls), 4) if recalls else None,
        "abstention_precision": round(abstention_precision, 4) if abstention_precision is not None else None,
        "hallucination_rate": round(hallucinations / total, 4),
        "numerical_accuracy": round(num_acc, 4) if num_acc is not None else None,
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "avg_query_cost_usd": round(avg_q_cost, 6),
        "ingestion_time_ms_total": round(ingestion_time_ms, 2),
        "ingestion_cost_usd_total": round(ingestion_cost_usd, 6),
        "amortized_cost_per_query_10q": round(
            avg_q_cost + (ingestion_cost_usd / (num_docs * amortize_over)), 6
        ),
        "by_category": by_category,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DocTrace comparative evaluation benchmark.")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["direct_pdf", "text_rag", "doctrace"],
        choices=[
            "direct_pdf",
            "text_rag",
            "doctrace",
            "doctrace_no_visual",
            "doctrace_no_validator",
            "doctrace_no_calc",
        ],
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of questions (0 = all).")
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    settings = Settings()
    if not settings.gemini_configured:
        print(
            "ERROR: GEMINI_API_KEY is not configured. Add it privately to .env and re-run.\n"
            "No benchmark scores were written (DocTrace never fabricates evaluation results).",
            file=sys.stderr,
        )
        return 2

    questions: list[dict[str, Any]] = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if args.limit > 0:
        questions = questions[: args.limit]

    doc_names = sorted({q["document"] for q in questions})
    missing_docs = [n for n in doc_names if not (DOCS_DIR / n).is_file()]
    if missing_docs:
        print(
            f"Missing benchmark PDFs: {missing_docs}. Run `python -m evaluation.generate_benchmark_pdfs` first.",
            file=sys.stderr,
        )
        return 2

    gemini_client = GeminiClient(settings)
    per_system_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in args.systems}
    ingest_stats: dict[str, dict[str, float]] = {s: {"time_ms": 0.0, "cost_usd": 0.0} for s in args.systems}

    with tempfile.TemporaryDirectory(prefix="doctrace_eval_") as tmpdir:
        eval_settings = settings.model_copy(update={"data_dir": Path(tmpdir)})
        db = Database(eval_settings.db_path)
        artifacts = ArtifactStore(eval_settings.artifacts_dir, max_image_dim=eval_settings.max_image_dim)
        pipeline = IngestionPipeline(eval_settings, db, artifacts, gemini_client=gemini_client)
        retriever = HybridRetriever(eval_settings, db, gemini_client=gemini_client)
        engine = AnswerEngine(eval_settings, db, artifacts, retriever, gemini_client)

        doc_ids: dict[str, str] = {}
        doc_pages: dict[str, int] = {}
        rag_chunks: dict[str, list[tuple[str, int, str]]] = {}

        needs_doctrace = any(s.startswith("doctrace") for s in args.systems)
        if needs_doctrace:
            for dname in doc_names:
                pdf_path = DOCS_DIR / dname
                pdf_bytes = pdf_path.read_bytes()
                did = f"eval_{uuid.uuid4().hex[:12]}"
                db.create_document(
                    did,
                    "eval",
                    dname,
                    hashlib.sha256(pdf_bytes).hexdigest(),
                    len(pdf_bytes),
                    DocumentStatus.UPLOADED,
                )
                artifacts.save_pdf(did, pdf_bytes)
                pipeline.ingest_document(did, pdf_bytes)
                doc_obj = db.get_document(did, "eval")
                assert doc_obj is not None
                doc_ids[dname] = did
                doc_pages[dname] = doc_obj.page_count
                for s in args.systems:
                    if s.startswith("doctrace"):
                        ingest_stats[s]["time_ms"] += doc_obj.ingestion_metrics.ingestion_time_ms
                        ingest_stats[s]["cost_usd"] += doc_obj.ingestion_metrics.estimated_cost_usd
                print(
                    f"[Ingested {dname}] status={doc_obj.status.value} pages={doc_obj.page_count} "
                    f"evidence={doc_obj.ingestion_metrics.evidence_count} "
                    f"time={doc_obj.ingestion_metrics.ingestion_time_ms}ms "
                    f"cost=${doc_obj.ingestion_metrics.estimated_cost_usd:.5f}"
                )

        if "text_rag" in args.systems:
            for dname in doc_names:
                import time
                t0 = time.perf_counter()
                rag_chunks[dname] = build_text_rag_chunks(DOCS_DIR / dname)
                ingest_stats["text_rag"]["time_ms"] += (time.perf_counter() - t0) * 1000.0

        for q in questions:
            dname = q["document"]
            pdf_path = DOCS_DIR / dname
            print(f"Running {q['id']} ({q['category']}) on {dname}...")
            for sys_name in args.systems:
                try:
                    if sys_name == "direct_pdf":
                        res = run_baseline_direct_pdf(pdf_path, q["question"], settings, gemini_client)
                    elif sys_name == "text_rag":
                        res = run_baseline_text_rag(rag_chunks[dname], q["question"], settings, gemini_client)
                    else:
                        req = AskRequest(
                            question=q["question"],
                            enable_visual=(sys_name != "doctrace_no_visual"),
                            enable_validator=(sys_name != "doctrace_no_validator"),
                            enable_calculator=(sys_name != "doctrace_no_calc"),
                        )
                        ask_resp = engine.ask(
                            document_id=doc_ids[dname],
                            doc_status=DocumentStatus.READY,
                            page_count=doc_pages[dname],
                            request=req,
                            request_id=new_request_id(),
                            session_id="eval",
                        )
                        res = doctrace_response_to_result(sys_name, ask_resp)
                except Exception as exc:
                    res = BaselineResult(
                        system=sys_name,
                        answer=None,
                        evidence_status="error",
                        source_pages=[],
                        pages_retrieved=[],
                        latency_ms=0.0,
                        input_tokens=0,
                        output_tokens=0,
                        estimated_cost_usd=0.0,
                        error=f"{type(exc).__name__}: {str(exc)[:200]}",
                    )
                score = score_prediction(q, res)
                per_system_rows[sys_name].append({
                    "id": q["id"],
                    "document": dname,
                    "category": q["category"],
                    "question": q["question"],
                    "expected_answer": q["expected_answer"],
                    "expected_pages": q["expected_pages"],
                    "expected_status": q["expected_status"],
                    "result": res.model_dump(),
                    "score": score,
                })
                mark = "PASS" if score["passed"] else "FAIL"
                print(f"  [{sys_name}] {mark} | status={res.evidence_status} | pages={res.source_pages} | {res.latency_ms:.0f}ms")

        db.close()

    report = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "model": settings.gemini_model,
        "pricing_note": "Cost figures are approximate estimates based on configured token pricing.",
        "summary": {
            s: summarize_system(
                per_system_rows[s],
                ingestion_time_ms=ingest_stats[s]["time_ms"],
                ingestion_cost_usd=ingest_stats[s]["cost_usd"],
            )
            for s in args.systems
        },
        "details": per_system_rows,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {args.out}")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
