"""Interview booking validation and persistence."""

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time

from email_validator import EmailNotValidError, validate_email
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Booking

logger = logging.getLogger(__name__)

BOOKING_FIELDS: tuple[str, ...] = ("name", "email", "date", "time")

FIELD_LABELS: dict[str, str] = {
    "name": "your full name",
    "email": "your email address",
    "date": "the interview date",
    "time": "the interview time",
}


@dataclass(slots=True)
class DraftValidation:
    valid: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def missing(self) -> list[str]:
        return [name for name in BOOKING_FIELDS if name not in self.valid]

    @property
    def is_complete(self) -> bool:
        return not self.missing and not self.errors


def _parse_time(value: str) -> time:
    cleaned = value.strip().upper().replace(".", "")
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p"):
        try:
            return datetime.strptime(cleaned, fmt).time()
        except ValueError:
            continue
    raise ValueError(value)


class BookingService:
    def __init__(self, db: Session) -> None:
        self._db = db

    @staticmethod
    def validate_draft(draft: dict[str, str], today: date | None = None) -> DraftValidation:
        """Validate extracted fields; drop invalid ones and collect error messages."""
        today = today or date.today()
        result = DraftValidation()

        name = draft.get("name", "").strip()
        if name:
            if len(name) >= 2 and re.search(r"[A-Za-z]", name):
                result.valid["name"] = name
            else:
                result.errors.append(f"'{name}' doesn't look like a full name.")

        email = draft.get("email", "").strip()
        if email:
            try:
                result.valid["email"] = validate_email(email, check_deliverability=False).normalized
            except EmailNotValidError:
                result.errors.append(f"'{email}' doesn't look like a valid email address.")

        raw_date = draft.get("date", "").strip()
        if raw_date:
            try:
                parsed_date = date.fromisoformat(raw_date)
            except ValueError:
                result.errors.append(f"I couldn't understand the date '{raw_date}'.")
            else:
                if parsed_date < today:
                    result.errors.append(f"{parsed_date:%B %d, %Y} is in the past - please pick a future date.")
                else:
                    result.valid["date"] = parsed_date.isoformat()

        raw_time = draft.get("time", "").strip()
        if raw_time:
            try:
                result.valid["time"] = _parse_time(raw_time).strftime("%H:%M")
            except ValueError:
                result.errors.append(f"I couldn't understand the time '{raw_time}'.")

        return result

    def create_booking(self, session_id: str, details: dict[str, str]) -> Booking:
        booking = Booking(
            session_id=session_id,
            name=details["name"],
            email=details["email"],
            interview_date=date.fromisoformat(details["date"]),
            interview_time=_parse_time(details["time"]),
            status="confirmed",
        )
        self._db.add(booking)
        self._db.commit()
        self._db.refresh(booking)
        logger.info("Saved booking #%d for %s", booking.id, booking.email)
        return booking

    def list_bookings(self) -> list[Booking]:
        return list(self._db.scalars(select(Booking).order_by(Booking.created_at.desc())))
