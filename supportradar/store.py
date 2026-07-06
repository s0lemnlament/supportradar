import psycopg
from psycopg.types.json import Jsonb

from .models import Report


class ReportStore:
    def __init__(self, database_url: str):
        self.database_url = database_url

    def initialize(self) -> None:
        with psycopg.connect(self.database_url, connect_timeout=5) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS support_reports (
                    id BIGSERIAL PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    report JSONB NOT NULL
                )
            """)

    def save(self, report: Report) -> None:
        with psycopg.connect(self.database_url, connect_timeout=5) as db:
            db.execute("INSERT INTO support_reports (report) VALUES (%s)", (Jsonb(report.model_dump(mode="json")),))

    def recent(self) -> list[dict]:
        with psycopg.connect(self.database_url, connect_timeout=5) as db:
            rows = db.execute("SELECT id, created_at, report FROM support_reports ORDER BY id DESC LIMIT 20").fetchall()
        return [{"id": row[0], "created_at": row[1].isoformat(), "report": row[2]} for row in rows]

    def get(self, report_id: int) -> Report | None:
        with psycopg.connect(self.database_url, connect_timeout=5) as db:
            row = db.execute("SELECT report FROM support_reports WHERE id = %s", (report_id,)).fetchone()
        return Report.model_validate(row[0]) if row else None
