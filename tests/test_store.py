from datetime import datetime, timezone
from unittest.mock import patch

from supportradar.models import Report
from supportradar.store import ReportStore


def test_store_loads_reports_using_parameterized_id():
    report = Report(as_of=datetime(2026, 12, 8, tzinfo=timezone.utc), window_days=14,
                    tickets_analyzed=0, embedding_mode="local", issues=[])
    store = ReportStore("test-only")
    with patch("supportradar.store.psycopg.connect") as connect:
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = (report.model_dump(mode="json"),)
        assert store.get(7) == report
        db.execute.assert_called_once_with("SELECT report FROM support_reports WHERE id = %s", (7,))
        db.execute.return_value.fetchone.return_value = None
        assert store.get(8) is None
