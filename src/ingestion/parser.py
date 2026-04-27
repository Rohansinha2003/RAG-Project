"""
src/ingestion/parser.py

Parse a PDF using unstructured.io with hi_res strategy.
Returns typed dataclass instances: TextBlock, TableBlock, ImageBlock.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import (
    Element,
    Table,
    Image as UnstrImage,
    NarrativeText,
    Title,
    ListItem,
    Header,
)


# ── Domain types ──────────────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0

    @classmethod
    def from_element(cls, el: Element) -> "BoundingBox":
        try:
            coords = el.metadata.coordinates
            if coords and coords.points:
                xs = [p[0] for p in coords.points]
                ys = [p[1] for p in coords.points]
                return cls(min(xs), min(ys), max(xs), max(ys))
        except Exception:
            pass
        return cls()

    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


@dataclass
class TextBlock:
    text: str
    page_number: int
    source_file: str
    bbox: BoundingBox = field(default_factory=BoundingBox)
    element_type: str = "text"


@dataclass
class TableBlock:
    text: str          # HTML or markdown representation
    page_number: int
    source_file: str
    bbox: BoundingBox = field(default_factory=BoundingBox)
    element_type: str = "table"


@dataclass
class ImageBlock:
    image_b64: str     # base64-encoded PNG/JPEG
    page_number: int
    source_file: str
    bbox: BoundingBox = field(default_factory=BoundingBox)
    element_type: str = "image"


# ── Parser ────────────────────────────────────────────────────────────────────

class PDFParser:
    """
    Parses a PDF file and returns three lists:
      - text_blocks   : TextBlock
      - table_blocks  : TableBlock
      - image_blocks  : ImageBlock
    """

    TEXT_TYPES = (NarrativeText, Title, ListItem, Header)

    def __init__(self, extract_images: bool = True) -> None:
        self.extract_images = extract_images

    def parse(
        self, pdf_path: str | Path
    ) -> tuple[list[TextBlock], list[TableBlock], list[ImageBlock]]:
        pdf_path = Path(pdf_path)
        source_file = pdf_path.name

        kwargs: dict[str, Any] = {
            "filename": str(pdf_path),
            "strategy": "hi_res",
            "infer_table_structure": True,
        }

        if self.extract_images:
            kwargs["extract_images_in_pdf"] = True

        elements: list[Element] = partition_pdf(**kwargs)

        text_blocks: list[TextBlock] = []
        table_blocks: list[TableBlock] = []
        image_blocks: list[ImageBlock] = []

        for el in elements:
            page_num: int = getattr(el.metadata, "page_number", 1) or 1
            bbox = BoundingBox.from_element(el)

            if isinstance(el, Table):
                table_text = el.metadata.text_as_html or el.text or ""
                table_blocks.append(
                    TableBlock(
                        text=table_text,
                        page_number=page_num,
                        source_file=source_file,
                        bbox=bbox,
                    )
                )

            elif isinstance(el, UnstrImage):
                # Extract embedded image bytes → base64
                img_b64 = self._extract_image_b64(el)
                if img_b64:
                    image_blocks.append(
                        ImageBlock(
                            image_b64=img_b64,
                            page_number=page_num,
                            source_file=source_file,
                            bbox=bbox,
                        )
                    )

            elif isinstance(el, self.TEXT_TYPES):
                text = el.text.strip()
                if text:
                    text_blocks.append(
                        TextBlock(
                            text=text,
                            page_number=page_num,
                            source_file=source_file,
                            bbox=bbox,
                        )
                    )

        return text_blocks, table_blocks, image_blocks

    @staticmethod
    def _extract_image_b64(el: UnstrImage) -> str:
        """Try to get base64 image from element metadata or bytes."""
        try:
            # unstructured >= 0.12 stores image in metadata
            img_bytes: bytes | None = getattr(el.metadata, "image", None)
            if img_bytes is None:
                img_bytes = getattr(el, "_image", None)
            if img_bytes:
                return base64.b64encode(img_bytes).decode("utf-8")
        except Exception:
            pass
        return ""
