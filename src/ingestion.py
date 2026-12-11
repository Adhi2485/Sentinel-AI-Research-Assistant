"""Bounded text extraction from untrusted PDF documents."""

import re

import fitz


def clean_text(text: str) -> str:
    """Normalize whitespace without discarding numeric research content."""
    return re.sub(r"\s+", " ", text).strip()


def extract_text_from_pdf(
    pdf_path: str,
    filename: str,
    *,
    max_pages: int = 500,
    max_chars: int = 2_000_000,
) -> list[dict]:
    if max_pages <= 0 or max_chars <= 0:
        raise ValueError("PDF extraction limits must be positive")
    try:
        with fitz.open(pdf_path) as document:
            if not document.is_pdf:
                raise ValueError("The uploaded file is not a PDF")
            if document.needs_pass:
                raise ValueError("Password-protected PDFs are not supported")
            if not 0 < len(document) <= max_pages:
                raise ValueError(f"PDF must contain between 1 and {max_pages} pages")
            pages = []
            total_chars = 0
            for number, page in enumerate(document, start=1):
                raw_text = page.get_text("text")
                total_chars += len(raw_text)
                if total_chars > max_chars:
                    raise ValueError(f"PDF text exceeds the {max_chars}-character limit")
                text = clean_text(raw_text)
                if text:
                    pages.append({"document_name": filename, "page_number": number, "text": text})
            if not pages:
                raise ValueError("No text could be extracted; scanned PDFs require OCR")
            return pages
    except (fitz.FileDataError, fitz.EmptyFileError) as exc:
        raise ValueError("The uploaded PDF is empty or invalid") from exc
