"""Safe local filesystem artifact management for PDFs and rendered page images."""

from __future__ import annotations

import io
import re
import shutil
from pathlib import Path
from typing import Optional

from PIL import Image

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{6,64}$")


class ArtifactStore:
    """Stores source PDFs and page PNGs safely under a root artifacts directory."""

    def __init__(self, artifacts_dir: Path, max_image_dim: int = 1600) -> None:
        self.artifacts_dir = Path(artifacts_dir).resolve()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.max_image_dim = max_image_dim

    def _validate_doc_id(self, document_id: str) -> str:
        if not _SAFE_ID_RE.match(document_id):
            raise ValueError(f"Invalid document_id format: {document_id!r}")
        return document_id

    def doc_dir(self, document_id: str) -> Path:
        safe_id = self._validate_doc_id(document_id)
        path = (self.artifacts_dir / safe_id).resolve()
        if path.parent != self.artifacts_dir:
            raise ValueError("Resolved document path escapes artifacts directory.")
        return path

    def pdf_path(self, document_id: str) -> Path:
        return self.doc_dir(document_id) / "source.pdf"

    def page_image_path(self, document_id: str, page: int) -> Path:
        if page < 1 or page > 10000:
            raise ValueError(f"Invalid page number: {page}")
        return self.doc_dir(document_id) / "pages" / f"page_{page:04d}.png"

    def save_pdf(self, document_id: str, pdf_bytes: bytes) -> Path:
        path = self.pdf_path(document_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pdf_bytes)
        return path

    def save_page_image(self, document_id: str, page: int, png_bytes: bytes) -> str:
        path = self.page_image_path(document_id, page)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png_bytes)
        return str(path.relative_to(self.artifacts_dir))

    def get_page_image_path(self, document_id: str, page: int) -> Optional[Path]:
        path = self.page_image_path(document_id, page)
        return path if path.is_file() else None

    def load_page_image_for_model(
        self,
        document_id: str,
        page: int,
        crop_bbox: Optional[list[float]] = None,
        prefer_jpeg: bool = True,
    ) -> tuple[bytes, str]:
        """Load page PNG (optionally cropped to normalized bbox) sized cleanly for Gemini."""
        path = self.page_image_path(document_id, page)
        if not path.is_file():
            raise FileNotFoundError(f"Page image not found: doc={document_id}, page={page}")

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if crop_bbox and len(crop_bbox) == 4:
                x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in crop_bbox]
                w, h = rgb.size
                # Add a small padding margin around visual crop for labels/axes
                pad_x = max(0.02, (x1 - x0) * 0.06)
                pad_y = max(0.02, (y1 - y0) * 0.06)
                px0 = int(max(0.0, x0 - pad_x) * w)
                py0 = int(max(0.0, y0 - pad_y) * h)
                px1 = int(min(1.0, x1 + pad_x) * w)
                py1 = int(min(1.0, y1 + pad_y) * h)
                if px1 - px0 >= 32 and py1 - py0 >= 32:
                    rgb = rgb.crop((px0, py0, px1, py1))

            if max(rgb.size) > self.max_image_dim:
                rgb.thumbnail((self.max_image_dim, self.max_image_dim), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            if prefer_jpeg:
                rgb.save(buf, format="JPEG", quality=88, optimize=True)
                return buf.getvalue(), "image/jpeg"
            rgb.save(buf, format="PNG", optimize=True)
            return buf.getvalue(), "image/png"

    def delete_document_artifacts(self, document_id: str) -> bool:
        try:
            target = self.doc_dir(document_id)
        except ValueError:
            return False
        if target.exists():
            shutil.rmtree(target)
            return True
        return False
