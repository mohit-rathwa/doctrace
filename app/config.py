"""Runtime configuration loaded from environment variables and optional .env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


class Settings(BaseModel):
    app_name: str = "DocTrace"
    app_version: str = "1.0.0"

    # Storage & resource limits
    data_dir: Path = Field(default_factory=lambda: Path(os.getenv("DATA_DIR", "./data")))
    max_file_size_mb: int = Field(default_factory=lambda: _env_int("MAX_FILE_SIZE_MB", 25))
    max_pages: int = Field(default_factory=lambda: _env_int("MAX_PAGES", 200))
    render_dpi: int = Field(default_factory=lambda: _env_int("RENDER_DPI", 150))
    ocr_dpi: int = Field(default_factory=lambda: _env_int("OCR_DPI", 200))
    max_image_dim: int = Field(default_factory=lambda: _env_int("MAX_IMAGE_DIM", 1600))
    max_image_bytes_per_request: int = Field(
        default_factory=lambda: _env_int("MAX_IMAGE_BYTES_PER_REQUEST", 15_000_000)
    )
    max_concurrent_ocr: int = Field(default_factory=lambda: _env_int("MAX_CONCURRENT_OCR", 2))

    # Scanned-page detection & OCR routing
    min_native_text_chars: int = Field(default_factory=lambda: _env_int("MIN_NATIVE_TEXT_CHARS", 40))
    scanned_image_area_ratio: float = Field(
        default_factory=lambda: _env_float("SCANNED_IMAGE_AREA_RATIO", 0.35)
    )
    scanned_max_native_chars: int = Field(
        default_factory=lambda: _env_int("SCANNED_MAX_NATIVE_CHARS", 200)
    )
    tesseract_cmd: Optional[str] = Field(
        default_factory=lambda: os.getenv("TESSERACT_CMD") or None
    )
    enable_easyocr: bool = Field(default_factory=lambda: _env_bool("ENABLE_EASYOCR", False))
    enable_gemini_ocr_fallback: bool = Field(
        default_factory=lambda: _env_bool("ENABLE_GEMINI_OCR_FALLBACK", True)
    )
    enable_visual_descriptions: bool = Field(
        default_factory=lambda: _env_bool("ENABLE_VISUAL_DESCRIPTIONS", True)
    )
    max_visual_desc_pages: int = Field(
        default_factory=lambda: _env_int("MAX_VISUAL_DESC_PAGES", 12)
    )

    # Retrieval & reasoning
    enable_embeddings: bool = Field(default_factory=lambda: _env_bool("ENABLE_EMBEDDINGS", False))
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    )
    top_k_initial_pages: int = Field(default_factory=lambda: _env_int("TOP_K_INITIAL_PAGES", 4))
    top_k_max_pages: int = Field(default_factory=lambda: _env_int("TOP_K_MAX_PAGES", 8))
    max_recovery_attempts: int = Field(
        default_factory=lambda: _env_int("MAX_RECOVERY_ATTEMPTS", 1)
    )
    enable_claim_verification: bool = Field(
        default_factory=lambda: _env_bool("ENABLE_CLAIM_VERIFICATION", True)
    )

    # Gemini API
    gemini_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )
    gemini_timeout_seconds: float = Field(
        default_factory=lambda: _env_float("GEMINI_TIMEOUT_SECONDS", 45.0)
    )
    gemini_max_retries: int = Field(default_factory=lambda: _env_int("GEMINI_MAX_RETRIES", 3))
    max_concurrent_gemini: int = Field(
        default_factory=lambda: _env_int("MAX_CONCURRENT_GEMINI", 4)
    )

    # Approximate USD pricing per 1M tokens (for observability estimates only)
    price_input_per_1m: float = Field(
        default_factory=lambda: _env_float("PRICE_INPUT_PER_1M", 0.30)
    )
    price_output_per_1m: float = Field(
        default_factory=lambda: _env_float("PRICE_OUTPUT_PER_1M", 2.50)
    )
    price_embedding_per_1m: float = Field(
        default_factory=lambda: _env_float("PRICE_EMBEDDING_PER_1M", 0.15)
    )

    # Security & logging
    require_session_header: bool = Field(
        default_factory=lambda: _env_bool("REQUIRE_SESSION_HEADER", False)
    )
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def db_path(self) -> Path:
        return self.data_dir / "doctrace.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        embedding_tokens: int = 0,
    ) -> float:
        cost = (
            (input_tokens / 1_000_000.0) * self.price_input_per_1m
            + (output_tokens / 1_000_000.0) * self.price_output_per_1m
            + (embedding_tokens / 1_000_000.0) * self.price_embedding_per_1m
        )
        return round(cost, 8)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
