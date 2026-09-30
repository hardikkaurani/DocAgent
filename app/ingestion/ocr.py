"""Tesseract-based OCR for scanned PDF pages and standalone images."""

from io import BytesIO

import pytesseract
from PIL import Image


def ocr_image_bytes(image_bytes: bytes) -> str:
    image = Image.open(BytesIO(image_bytes))
    return pytesseract.image_to_string(image).strip()


def ocr_pdf_page(pdf_path: str, page_number: int, dpi: int = 200) -> str:
    """OCR a single 1-indexed page of a PDF by rasterizing it with pdf2image."""
    from pdf2image import convert_from_path

    pages = convert_from_path(
        pdf_path, dpi=dpi, first_page=page_number, last_page=page_number
    )
    if not pages:
        return ""
    return pytesseract.image_to_string(pages[0]).strip()
