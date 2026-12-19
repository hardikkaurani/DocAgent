"""Tesseract-based OCR for scanned PDF pages and standalone images."""

from io import BytesIO

import pytesseract
from PIL import Image, UnidentifiedImageError

from app.config import get_settings


def _configure_image_limits() -> None:
    Image.MAX_IMAGE_PIXELS = get_settings().max_image_pixels


def ocr_image_bytes(image_bytes: bytes) -> str:
    _configure_image_limits()
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            return pytesseract.image_to_string(image).strip()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("Invalid or unsupported image file") from exc


def ocr_pdf_page(pdf_path: str, page_number: int, dpi: int | None = None) -> str:
    """OCR a single 1-indexed page of a PDF by rasterizing it with pdf2image."""
    if page_number < 1:
        raise ValueError("page_number must be >= 1")
    _configure_image_limits()
    effective_dpi = dpi if dpi is not None else get_settings().ocr_dpi

    from pdf2image import convert_from_path

    pages = convert_from_path(
        pdf_path, dpi=effective_dpi, first_page=page_number, last_page=page_number
    )
    if not pages:
        return ""
    try:
        return pytesseract.image_to_string(pages[0]).strip()
    finally:
        for page_img in pages:
            page_img.close()
