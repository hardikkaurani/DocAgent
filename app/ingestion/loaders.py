"""Load PDFs, images, and plain text into per-page text, OCR'ing scanned pages."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import get_settings
from app.ingestion.ocr import ocr_image_bytes, ocr_pdf_page

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "TIFF", "BMP"}
MIN_EXTRACTABLE_CHARS = 20  # below this, a PDF page is treated as scanned


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails content or resource validation."""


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
    raise DocumentValidationError(f"Unsupported file type: {ext}")


def _load_pdf(file_path: str) -> list[Page]:
    path = Path(file_path)
    with path.open("rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        raise DocumentValidationError("File content is not a valid PDF")

    try:
        reader = PdfReader(file_path)
    except (PdfReadError, OSError, ValueError) as exc:
        raise DocumentValidationError("Invalid or corrupted PDF file") from exc

    if reader.is_encrypted:
        raise DocumentValidationError("Encrypted PDFs are not supported")

    max_pages = get_settings().max_pdf_pages
    num_pages = len(reader.pages)
    if num_pages == 0:
        raise DocumentValidationError("PDF contains no pages")
    if num_pages > max_pages:
        raise DocumentValidationError(
            f"PDF exceeds maximum allowed page count ({num_pages} > {max_pages})"
        )

    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            raise DocumentValidationError(f"Failed to parse PDF page {i}") from exc
        if len(text) < MIN_EXTRACTABLE_CHARS:
            ocr_text = ocr_pdf_page(file_path, i)
            pages.append(Page(page_number=i, text=ocr_text, ocr=True))
        else:
            pages.append(Page(page_number=i, text=text, ocr=False))
    return pages


def _load_image(file_path: str) -> list[Page]:
    settings = get_settings()
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    image_bytes = Path(file_path).read_bytes()
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            if img.format not in ALLOWED_IMAGE_FORMATS:
                raise DocumentValidationError("Unsupported image format")
            img.verify()
    except DocumentValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise DocumentValidationError("Invalid or corrupted image file") from exc

    try:
        text = ocr_image_bytes(image_bytes)
    except ValueError as exc:
        raise DocumentValidationError(str(exc)) from exc
    return [Page(page_number=1, text=text, ocr=True)]


def _load_text(file_path: str) -> list[Page]:
    raw_bytes = Path(file_path).read_bytes()
    if b"\x00" in raw_bytes:
        raise DocumentValidationError("Text file contains invalid binary data")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentValidationError("Text file must be valid UTF-8") from exc
    return [Page(page_number=1, text=text, ocr=False)]
