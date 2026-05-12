import csv
import io
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .models import Release, Ticket

Model = TypeVar("Model", bound=BaseModel)


def _read(content: bytes, schema: type[Model], header: list[str], key: str, limit: int) -> list[Model]:
    if len(content) > 2 * 1024 * 1024:
        raise ValueError("CSV file exceeds 2 MB")
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        if reader.fieldnames != header:
            raise ValueError(f"Expected CSV header: {','.join(header)}")
        output = []
        seen = set()
        for row_number, row in enumerate(reader, 2):
            if row_number > limit + 1:
                raise ValueError(f"At most {limit} records per export")
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Invalid column count at row {row_number}")
            try:
                record = schema.model_validate({name: value.strip() for name, value in row.items()})
            except ValidationError as error:
                raise ValueError(f"Invalid data at row {row_number}: {error.errors()[0]['msg']}") from error
            identity = getattr(record, key)
            if identity in seen:
                raise ValueError(f"Duplicate {key} at row {row_number}")
            seen.add(identity)
            output.append(record)
        return output
    except (UnicodeDecodeError, csv.Error) as error:
        raise ValueError("Invalid UTF-8 CSV") from error


def read_tickets(content: bytes) -> list[Ticket]:
    tickets = _read(content, Ticket, ["id", "created_at", "severity", "text"], "id", 2000)
    if not tickets:
        raise ValueError("At least one ticket is required")
    return tickets


def read_releases(content: bytes) -> list[Release]:
    return _read(content, Release, ["version", "date", "notes"], "version", 1000)
