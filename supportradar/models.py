from datetime import datetime, timezone
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


def validate_timestamp_input(value):
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})", value
    ):
        raise ValueError("timestamp must be an RFC3339 string with timezone")
    return value


class Ticket(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: Annotated[str, Field(min_length=1, max_length=100)]
    created_at: datetime
    severity: Annotated[int, Field(ge=1, le=5)]
    text: Annotated[str, Field(min_length=1, max_length=12000)]

    @field_validator("created_at", mode="before")
    @classmethod
    def validate_date_input(cls, value):
        return validate_timestamp_input(value)

    @field_validator("created_at")
    @classmethod
    def utc_date(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamp must include timezone")
        return value.astimezone(timezone.utc)


class Release(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    version: Annotated[str, Field(min_length=1, max_length=100)]
    date: datetime
    notes: Annotated[str, Field(max_length=4000)]

    @field_validator("date", mode="before")
    @classmethod
    def validate_date_input(cls, value):
        return validate_timestamp_input(value)

    @field_validator("date")
    @classmethod
    def utc_date(cls, value: datetime) -> datetime:
        return Ticket.utc_date(value)


class Issue(BaseModel):
    title: str
    current_count: int
    baseline_count: int
    max_severity: int
    priority_score: int
    spike: bool
    related_release: Release | None
    evidence: list[Ticket]
    engineering_task: str


class Report(BaseModel):
    as_of: datetime
    window_days: int
    tickets_analyzed: int
    embedding_mode: str
    issues: list[Issue]
