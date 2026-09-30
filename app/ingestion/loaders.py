"""Load PDFs, images, and plain text into per-page text, OCR'ing scanned pages."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from app.ingestion.ocr import ocr_image_bytes, ocr_pdf_page

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
MIN_EXTRACTABLE_CHARS = 20  # below this, a PDF page is treated as scanned


@dataclass
class Page:
    page_number: int  # 1-indexed
    text: str
    ocr: bool


def load_document(file_path: str) -> list[Page]:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return _load_pdf(file_path)
    if ext in IMAGE_EXTENSIONS:
        return _load_image(file_path)
    if ext in {".txt", ".md"}:
        return _load_text(file_path)
    raise ValueError(f"Unsupported file type: {ext}")


def _load_pdf(file_path: str) -> list[Page]:
    reader = PdfReader(file_path)
    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < MIN_EXTRACTABLE_CHARS:
            ocr_text = ocr_pdf_page(file_path, i)
            pages.append(Page(page_number=i, text=ocr_text, ocr=True))
        else:
            pages.append(Page(page_number=i, text=text, ocr=False))
    return pages


def _load_image(file_path: str) -> list[Page]:
    with open(file_path, "rb") as f:
        image_bytes = f.read()
    text = ocr_image_bytes(image_bytes)
    return [Page(page_number=1, text=text, ocr=True)]


def _load_text(file_path: str) -> list[Page]:
    text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    return [Page(page_number=1, text=text, ocr=False)]
