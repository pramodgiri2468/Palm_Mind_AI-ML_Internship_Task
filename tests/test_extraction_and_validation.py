import io
from datetime import date

import pytest
from reportlab.pdfgen import canvas

from app.core.exceptions import EmptyDocumentError, UnsupportedFileTypeError
from app.services.booking_service import BookingService
from app.services.text_extraction import extract_text


def make_pdf(text: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 720, text)
    pdf.save()
    return buffer.getvalue()


def test_extract_txt() -> None:
    assert extract_text("notes.txt", b"  hello world  ") == "hello world"


def test_extract_txt_latin1_fallback() -> None:
    assert extract_text("notes.txt", "café".encode("latin-1")) == "café"


def test_extract_pdf() -> None:
    assert "Qdrant stores vectors" in extract_text("doc.pdf", make_pdf("Qdrant stores vectors"))


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text("image.png", b"data")


def test_empty_file() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text("empty.txt", b"   \n ")


def test_broken_pdf() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text("broken.pdf", b"this is not a pdf")


# Booking draft validation
TODAY = date(2026, 12, 19)


def test_valid_draft_is_complete() -> None:
    result = BookingService.validate_draft(
        {"name": "Asha Rai", "email": "Asha@Example.com", "date": "2026-12-24", "time": "2:30 PM"}, today=TODAY
    )
    assert result.is_complete
    assert result.valid["time"] == "14:30"


def test_invalid_values_are_reported_and_dropped() -> None:
    result = BookingService.validate_draft(
        {"name": "Asha", "email": "not-an-email", "date": "2026-12-01", "time": "25:99"}, today=TODAY
    )
    assert not result.is_complete
    assert set(result.missing) == {"email", "date", "time"}
    assert len(result.errors) == 3


def test_missing_fields() -> None:
    result = BookingService.validate_draft({"name": "Asha Rai"}, today=TODAY)
    assert result.missing == ["email", "date", "time"]
    assert not result.errors
