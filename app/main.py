"""FastAPI application entrypoint, dependency wiring, middleware, and error handlers."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from app.api.documents import router as documents_router
from app.api.questions import router as questions_router
from app.config import Settings, get_settings
from app.ingestion.ocr import find_tesseract_binary
from app.ingestion.pipeline import IngestionPipeline
from app.observability import configure_logging, log_event, new_request_id, request_id_var
from app.reasoning.answer_engine import AnswerEngine
from app.reasoning.gemini_client import GeminiClient
from app.retrieval.retriever import HybridRetriever
from app.schemas import HealthResponse
from app.storage.artifacts import ArtifactStore
from app.storage.database import Database

logger = logging.getLogger(__name__)
_DEMO_HTML = Path(__file__).resolve().parent.parent / "demo" / "index.html"


def create_app(
    settings: Optional[Settings] = None,
    gemini_client: Optional[GeminiClient] = None,
) -> FastAPI:
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.db.close()

    app = FastAPI(
        title="DocTrace — Multimodal Document Intelligence Engine",
        description=(
            "Evidence-first multimodal retrieval, deterministic numerical reasoning, "
            "citation validation, and abstention over complex PDFs."
        ),
        version=cfg.app_version,
        lifespan=lifespan,
    )

    db = Database(cfg.db_path)
    artifacts = ArtifactStore(cfg.artifacts_dir, max_image_dim=cfg.max_image_dim)
    gclient = gemini_client or GeminiClient(cfg)
    pipeline = IngestionPipeline(cfg, db, artifacts, gemini_client=gclient)
    retriever = HybridRetriever(cfg, db, gemini_client=gclient)
    engine = AnswerEngine(cfg, db, artifacts, retriever, gclient)

    app.state.settings = cfg
    app.state.db = db
    app.state.artifacts = artifacts
    app.state.gemini_client = gclient
    app.state.ingestion_pipeline = pipeline
    app.state.retriever = retriever
    app.state.answer_engine = engine

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-Id") or new_request_id()
        token = request_id_var.set(req_id)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-Id"] = req_id
            log_event(
                logger,
                "http_request",
                logging.INFO,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        req_id = request_id_var.get()
        if isinstance(exc.detail, dict):
            payload = dict(exc.detail)
            payload.setdefault("error_code", "HTTP_ERROR")
            payload.setdefault("message", str(exc.detail))
            payload["request_id"] = req_id
        else:
            payload = {
                "error_code": "HTTP_ERROR",
                "message": str(exc.detail),
                "request_id": req_id,
            }
        return JSONResponse(status_code=exc.status_code, content=payload)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        req_id = request_id_var.get()
        log_event(
            logger,
            "unhandled_exception",
            logging.ERROR,
            path=request.url.path,
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_ERROR",
                "message": "An unexpected internal error occurred.",
                "request_id": req_id,
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        db_ok = app.state.db.ping()
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            version=cfg.app_version,
            gemini_configured=app.state.gemini_client.is_configured,
            gemini_model=app.state.gemini_client.model_name,
            tesseract_available=find_tesseract_binary(cfg.tesseract_cmd) is not None,
            easyocr_enabled=cfg.enable_easyocr,
            embeddings_enabled=cfg.enable_embeddings,
            visual_descriptions_enabled=cfg.enable_visual_descriptions,
            db_ok=db_ok,
        )

    @app.get("/", include_in_schema=False)
    async def serve_demo():
        if _DEMO_HTML.is_file():
            return FileResponse(str(_DEMO_HTML), media_type="text/html")
        return JSONResponse({"message": "DocTrace API is running. Visit /docs for OpenAPI."})

    app.include_router(documents_router)
    app.include_router(questions_router)
    return app


app = create_app()
