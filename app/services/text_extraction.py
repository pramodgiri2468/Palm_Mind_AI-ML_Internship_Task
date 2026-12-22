"""Text extraction for uploaded .pdf and .txt files."""

import io
import logging
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.exceptions import EmptyDocumentError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


def get_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def validate_extension(filename: str) -> str:
    extension = get_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension or 'unknown'}'. Only .pdf and .txt files are allowed."
        )
    return extension


def extract_text_from_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise EmptyDocumentError(f"Could not read the PDF file: {exc}") from exc
    return "\n\n".join(pages)


def extract_text_from_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("File is not valid UTF-8, falling back to latin-1")
        return data.decode("latin-1")


def extract_text(filename: str, data: bytes) -> str:
    extension = validate_extension(filename)
    text = extract_text_from_pdf(data) if extension == ".pdf" else extract_text_from_txt(data)
    text = text.strip()
    if not text:
        raise EmptyDocumentError(
            "No text could be extracted from the file. (Scanned PDFs without a text layer are not supported.)"
        )
    return text
