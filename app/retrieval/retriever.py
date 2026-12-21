"""Modality-aware hybrid retriever with table-continuation and bounded page expansion."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import Settings
from app.retrieval.index import BM25Index, cosine_rankings, reciprocal_rank_fusion
from app.schemas import EvidenceRecord, EvidenceType, PageSummary
from app.storage.database import Database

_VISUAL_CUES = {
    "chart", "graph", "plot", "figure", "fig", "diagram", "bar", "bars", "line",
    "axis", "axes", "legend", "curve", "arrow", "arrows", "architecture", "flow",
    "flowchart", "schematic", "wiring", "block", "image", "photo", "visual",
    "trend", "slope", "peak", "component", "components", "connected", "connects",
    "module", "modules", "pipeline", "labeled", "labelled", "feedback", "loop",
}

_TABLE_CUES = {
    "table", "row", "rows", "column", "columns", "header", "headers", "schedule",
    "breakdown", "quarter", "q1", "q2", "q3", "q4", "annual", "matrix", "spec",
    "specification", "specifications", "threshold", "rate", "rates", "metric",
    "metrics", "expense", "expenses", "revenue", "domestic", "international",
    "maintenance", "interval", "region", "regional", "value", "values",
}

_CALC_CUES = {
    "sum", "total", "combined", "average", "avg", "mean", "min", "minimum",
    "max", "maximum", "highest", "lowest", "largest", "smallest", "difference",
    "diff", "change", "growth", "increase", "increased", "decrease", "decreased",
    "percent", "percentage", "%", "ratio", "margin", "compare", "comparison",
    "more", "less", "exceed", "between", "across", "growth rate", "calculate",
}

_PAGE_REF_RE = re.compile(r"\b(?:page|p\.?)\s*(\d+)\b", re.IGNORECASE)


@dataclass
class QueryIntent:
    wants_visual: bool = False
    wants_table: bool = False
    wants_calc: bool = False
    explicit_pages: list[int] = field(default_factory=list)


@dataclass
class RetrievalBundle:
    selected_pages: list[int] = field(default_factory=list)
    image_pages: list[int] = field(default_factory=list)
    evidence_records: list[EvidenceRecord] = field(default_factory=list)
    page_scores: dict[int, float] = field(default_factory=dict)
    query_intent: QueryIntent = field(default_factory=QueryIntent)
    retrieval_ms: float = 0.0
    embedding_tokens: int = 0
    expanded: bool = False


def analyze_query_intent(question: str) -> QueryIntent:
    q_low = question.lower()
    words = set(re.findall(r"[a-zA-Z0-9%]+", q_low))
    explicit_pages = [int(m.group(1)) for m in _PAGE_REF_RE.finditer(question)]
    return QueryIntent(
        wants_visual=bool(words & _VISUAL_CUES),
        wants_table=bool(words & _TABLE_CUES),
        wants_calc=bool(words & _CALC_CUES) or ("%" in question) or ("how much" in q_low) or ("how many" in q_low),
        explicit_pages=explicit_pages,
    )


class HybridRetriever:
    """Retrieves relevant pages and multi-modal evidence without relying solely on vectors."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        gemini_client: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.gemini_client = gemini_client

    def retrieve(
        self,
        document_id: str,
        question: str,
        top_k: Optional[int] = None,
        expand: bool = False,
        exclude_pages: Optional[list[int]] = None,
        enable_visual: bool = True,
        force_visual: bool = False,
    ) -> RetrievalBundle:
        t0 = time.perf_counter()
        pages_meta: dict[int, PageSummary] = {
            p.page: p for p in self.db.get_pages(document_id)
        }
        all_evidence = self.db.get_document_evidence(document_id)
        if not all_evidence or not pages_meta:
            return RetrievalBundle(retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        intent = analyze_query_intent(question)
        k_limit = top_k or (
            self.settings.top_k_max_pages if expand else self.settings.top_k_initial_pages
        )
        # Ensure we don't exceed document page count
        k_limit = min(max(1, k_limit), len(pages_meta))

        # Index searchable records (include visual descriptions as search aids!)
        searchable = [
            r
            for r in all_evidence
            if r.type != EvidenceType.PAGE_IMAGE and len(r.content.strip()) > 0
        ]
        if not searchable:
            searchable = all_evidence

        doc_ids = [r.evidence_id for r in searchable]
        doc_texts = [r.content for r in searchable]
        by_id = {r.evidence_id: r for r in all_evidence}

        bm25 = BM25Index(doc_ids, doc_texts)
        bm25_hits = bm25.score(question)

        rankings: list[list[tuple[str, float]]] = []
        if bm25_hits:
            rankings.append(bm25_hits)

        emb_tokens = 0
        if (
            self.settings.enable_embeddings
            and self.gemini_client is not None
            and self.gemini_client.is_configured
        ):
            stored_vecs = self.db.get_embeddings(document_id, self.settings.embedding_model)
            if stored_vecs:
                try:
                    q_vecs, emb_tokens = self.gemini_client.embed_texts([question])
                    if q_vecs:
                        sem_hits = cosine_rankings(q_vecs[0], stored_vecs)
                        if sem_hits:
                            rankings.append(sem_hits)
                except Exception:
                    pass

        fused_evidence = reciprocal_rank_fusion(rankings, k=60) if rankings else {}

        # Aggregate evidence scores to page level
        page_ev_scores: dict[int, list[float]] = {p: [] for p in pages_meta}
        for eid, score in fused_evidence.items():
            rec = by_id.get(eid)
            if not rec:
                continue
            page_ev_scores.setdefault(rec.page, []).append(score)
            # If a merged table matches, credit ALL constituent pages!
            if rec.type == EvidenceType.MERGED_TABLE:
                for mp in rec.context.get("pages", []):
                    if mp in page_ev_scores:
                        page_ev_scores[mp].append(score * 0.95)

        page_scores: dict[int, float] = {}
        for page_num, meta in pages_meta.items():
            evs = sorted(page_ev_scores.get(page_num, []), reverse=True)
            base_score = (evs[0] if evs else 0.0) + 0.5 * sum(evs[1:4])

            # Gentle modality-aware structural priors (never overpower strong lexical matches)
            bonus = 0.0
            if page_num in intent.explicit_pages:
                bonus += 0.04
            if enable_visual and intent.wants_visual:
                if meta.has_visual_description:
                    bonus += 0.015
                if meta.visual_count > 0:
                    bonus += 0.012
            if intent.wants_table and meta.table_count > 0:
                bonus += 0.010
            if meta.is_scanned and base_score > 0:
                bonus += 0.005

            page_scores[page_num] = round(base_score + bonus, 6)

        ranked_pages = sorted(
            page_scores.keys(),
            key=lambda p: (page_scores[p], -p),
            reverse=True,
        )

        # Pick initial top pages
        selected_set: list[int] = []
        for p in ranked_pages:
            if len(selected_set) >= k_limit:
                break
            if p not in selected_set:
                selected_set.append(p)

        # If BM25 had zero hits and query wants visuals, ensure visual pages aren't missed
        if enable_visual and (intent.wants_visual or expand or force_visual):
            visual_pages = [
                p for p, m in sorted(pages_meta.items()) if m.visual_count > 0 or m.is_scanned
            ]
            for vp in visual_pages:
                if vp not in selected_set and len(selected_set) < min(
                    self.settings.top_k_max_pages, k_limit + 2
                ):
                    selected_set.append(vp)

        # Ensure pages linked via cross-page table continuations are pulled together
        continuation_links: dict[int, set[int]] = {}
        for r in all_evidence:
            if r.type == EvidenceType.TABLE_SUMMARY:
                cont_next = r.context.get("continued_on_page")
                cont_prev = r.context.get("continuation_from_page")
                if isinstance(cont_next, int):
                    continuation_links.setdefault(r.page, set()).add(cont_next)
                if isinstance(cont_prev, int):
                    continuation_links.setdefault(r.page, set()).add(cont_prev)
            elif r.type == EvidenceType.MERGED_TABLE:
                chain_pages = r.context.get("pages", [])
                for cp in chain_pages:
                    if isinstance(cp, int):
                        for other in chain_pages:
                            if other != cp and isinstance(other, int):
                                continuation_links.setdefault(cp, set()).add(other)

        hard_cap = self.settings.top_k_max_pages if expand else max(k_limit + 2, self.settings.top_k_initial_pages + 2)
        hard_cap = min(hard_cap, len(pages_meta))
        for p in list(selected_set):
            for linked in sorted(continuation_links.get(p, set())):
                if linked not in selected_set and linked in pages_meta and len(selected_set) < hard_cap:
                    selected_set.append(linked)

        # During recovery expansion, also pull immediate neighboring pages of the top-1 page
        if expand and selected_set:
            top_p = selected_set[0]
            for neighbor in (top_p - 1, top_p + 1):
                if neighbor in pages_meta and neighbor not in selected_set and len(selected_set) < self.settings.top_k_max_pages:
                    selected_set.append(neighbor)

        selected_pages = sorted(selected_set)

        # Decide which selected pages need rendered page images attached to Gemini.
        # Avoid attaching pure text-only pages unless force_visual/expand is set — cuts token cost & latency.
        image_pages: list[int] = []
        if enable_visual:
            for p in selected_pages:
                meta = pages_meta[p]
                if (
                    force_visual
                    or expand
                    or meta.is_scanned
                    or meta.needs_visual_inspection
                    or meta.visual_count > 0
                ):
                    image_pages.append(p)
            # If the user explicitly asks a visual question and no visual page was flagged yet, attach top page
            if intent.wants_visual and not image_pages and selected_pages:
                image_pages.append(ranked_pages[0])

        # Collect evidence records for selected pages (keeping cell records compact!)
        page_set = set(selected_pages)
        selected_evidence: list[EvidenceRecord] = []
        for r in all_evidence:
            if r.page in page_set:
                selected_evidence.append(r)
            elif r.type == EvidenceType.MERGED_TABLE and any(
                mp in page_set for mp in r.context.get("pages", [])
            ):
                selected_evidence.append(r)

        selected_evidence = _compact_table_cells_if_needed(selected_evidence, max_records=180)

        return RetrievalBundle(
            selected_pages=selected_pages,
            image_pages=sorted(set(image_pages)),
            evidence_records=selected_evidence,
            page_scores={p: page_scores[p] for p in selected_pages},
            query_intent=intent,
            retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            embedding_tokens=emb_tokens,
            expanded=expand,
        )


def _compact_table_cells_if_needed(
    records: list[EvidenceRecord],
    max_records: int = 180,
) -> list[EvidenceRecord]:
    """Prevent giant tables from blowing up prompt context while keeping summaries & key blocks intact."""
    if len(records) <= max_records:
        return records
    priority = [r for r in records if r.type != EvidenceType.TABLE_CELL]
    cells = [r for r in records if r.type == EvidenceType.TABLE_CELL]
    remaining = max(0, max_records - len(priority))
    if remaining == 0:
        return priority[:max_records]
    kept = priority + cells[:remaining]
    kept.sort(key=lambda r: (r.page, r.reading_order, r.evidence_id))
    return kept
