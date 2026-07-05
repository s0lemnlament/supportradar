from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from supportradar.analysis import analyze
from supportradar.app import app
from supportradar.embeddings import LocalEmbedder, OpenAIEmbedder
from supportradar.imports import read_releases, read_tickets
from supportradar.models import Ticket

ROOT = Path(__file__).resolve().parents[1]
END = datetime(2026, 12, 8, tzinfo=timezone.utc)


def fixture(name):
    return (ROOT / "demo" / name).read_bytes()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(app) as client:
        yield client


def test_demo_api_and_dashboard(client):
    response = client.get("/api/demo")
    assert response.status_code == 200
    report = response.json()
    assert report["tickets_analyzed"] == 13
    top = report["issues"][0]
    assert (top["current_count"], top["baseline_count"], top["priority_score"]) == (5, 1, 50)
    assert top["spike"] is True
    assert top["related_release"]["version"] == "v2.14.0"
    assert len(top["evidence"]) == 5
    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert "Priority 50" in dashboard.text
    assert "Complaint spike" in dashboard.text


def test_upload_and_validation(client):
    files = {
        "tickets": ("tickets.csv", fixture("tickets.csv"), "text/csv"),
        "releases": ("releases.csv", fixture("releases.csv"), "text/csv"),
    }
    response = client.post("/api/analyze", files=files, data={"as_of": "2026-12-08"})
    assert response.status_code == 200
    assert response.json()["issues"][0]["priority_score"] == 50
    response = client.post("/analyze", files=files, data={"as_of": "2026-12-08"})
    assert response.status_code == 200
    assert "Priority 50" in response.text
    files["tickets"] = ("tickets.csv", b"bad,header\nfoo,bar", "text/csv")
    assert client.post("/api/analyze", files=files, data={"as_of": "2026-12-08"}).status_code == 422
    assert client.get("/api/history").status_code == 503


@pytest.mark.parametrize("data", [
    b"wrong,header\nfoo,bar",
    b"id,created_at,severity,text\n1,2026-12-01T10:00:00Z,6,broken",
    b"id,created_at,severity,text\n1,2026-12-01T10:00:00Z,2,broken\n1,2026-12-01T10:00:00Z,2,duplicate",
    b"id,created_at,severity,text\n1,2026-12-01T10:00:00,2,ticket",
])
def test_invalid_csv(data):
    with pytest.raises(ValueError):
        read_tickets(data)


def test_window_boundaries():
    tickets = [Ticket(id=str(i), created_at=datetime.fromisoformat(d), severity=3, text="report timeout") for i, d in enumerate([
        "2026-11-10T00:00:00+00:00", "2026-11-24T00:00:00+00:00", "2026-12-08T00:00:00+00:00"
    ])]
    report = analyze(tickets, [], LocalEmbedder(), END)
    assert report.tickets_analyzed == 2
    assert report.issues[0].current_count == report.issues[0].baseline_count == 1
    assert not report.issues[0].spike


def test_embedding_provider_order_and_payload():
    import json

    def handler(request):
        assert request.headers["Authorization"] == "Bearer mock-key"
        assert json.loads(request.content)["input"] == ["a", "b"]
        return httpx.Response(200, json={"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        vectors = OpenAIEmbedder("mock-key", client=client).embed(["a", "b"])
    assert vectors == [[1, 0], [0, 1]]


def test_release_validation():
    with pytest.raises(ValueError):
        read_releases(b"version,date,notes\nv1,not-a-date,test")


def test_direct_models_reject_blank_text_and_unix_timestamp():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Ticket(id="  ", created_at=END, severity=2, text="valid")
    with pytest.raises(ValidationError):
        Ticket(id="1", created_at=END, severity=2, text="  ")
    with pytest.raises(ValidationError):
        Ticket(id="1", created_at="1700000000", severity=2, text="valid")


def test_unicode_embedding_uses_complaint_text():
    vector, equivalent = LocalEmbedder().embed(["Ошибка оплаты", "ОШИБКА ОПЛАТЫ"])
    assert any(vector)
    assert vector == equivalent


def test_extreme_vectors_remain_clusterable():
    class ExtremeEmbedder:
        mode = "test"
        threshold = 0.9

        def embed(self, texts):
            return [[1e300, 1e300] for _ in texts]

    tickets = [Ticket(id=str(i), created_at=END.replace(day=7), severity=2, text="complaint") for i in range(2)]
    report = analyze(tickets, [], ExtremeEmbedder(), END)
    assert len(report.issues) == 1
    assert report.issues[0].current_count == 2


def test_bad_provider_rows_are_rejected():
    from supportradar.embeddings import EmbeddingError

    def handler(request):
        return httpx.Response(200, json={"data": [{"index": True, "embedding": [1, 0]}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(EmbeddingError):
            OpenAIEmbedder("mock", client=client).embed(["complaint"])


def test_custom_window_and_demo_offline(client, monkeypatch):
    files = {
        "tickets": ("tickets.csv", fixture("tickets.csv"), "text/csv"),
        "releases": ("releases.csv", fixture("releases.csv"), "text/csv"),
    }
    response = client.post("/api/analyze", files=files, data={"as_of": "2026-12-08", "window_days": 7})
    assert response.status_code == 200
    assert response.json()["window_days"] == 7
    response = client.post("/api/analyze", files=files, data={"as_of": "2026-12-08", "window_days": 91})
    assert response.status_code == 422
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    demo = client.get("/api/demo")
    assert demo.status_code == 200
    assert demo.json()["embedding_mode"] == "local lexical demo"


def test_saved_report_lookup(client, monkeypatch):
    from supportradar.models import Report

    report = Report.model_validate(client.get("/api/demo").json())

    class Store:
        def get(self, report_id):
            return report if report_id == 42 else None

    assert client.get("/api/history/42").status_code == 503
    monkeypatch.setattr(app.state, "store", Store())
    assert client.get("/api/history/42").json() == report.model_dump(mode="json")
    assert client.get("/api/history/99").status_code == 404
    assert client.get("/api/history/0").status_code == 404
