from __future__ import annotations

from io import BytesIO
import fitz  # pymupdf
from PIL import Image
from pypdf import PdfReader
import pytesseract


def extract_text_with_ocr(pdf_bytes: bytes, min_text_chars: int = 40) -> str:
    """Extract text from a PDF using pypdf first, falling back to Tesseract OCR per page."""
    reader = PdfReader(BytesIO(pdf_bytes))
    native_pages: list[str] = []
    for page in reader.pages:
        native_pages.append((page.extract_text() or "").strip())

    combined_native = "\n\n".join(p for p in native_pages if p).strip()
    if len(combined_native) >= min_text_chars:
        return combined_native

    # Fallback to OCR via PyMuPDF + Tesseract for scanned/image PDFs
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    ocr_pages: list[str] = []
    try:
        for idx, page in enumerate(doc, start=1):
            # 200 DPI gives solid OCR readability without excessive memory use
            pix = page.get_pixmap(dpi=200)
            img = Image.open(BytesIO(pix.tobytes("png")))
            ocr_text = pytesseract.image_to_string(img).strip()
            if ocr_text:
                ocr_pages.append(f"--- Page {idx} (OCR) ---\n{ocr_text}")
    finally:
        doc.close()

    return "\n\n".join(ocr_pages).strip()