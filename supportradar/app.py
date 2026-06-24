import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timezone
from pathlib import Path

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from .analysis import analyze
from .embeddings import EmbeddingError, LocalEmbedder, OpenAIEmbedder
from .imports import read_releases, read_tickets
from .models import Report
from .store import ReportStore

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = Jinja2Templates(directory=str(ROOT / "supportradar" / "templates"))
DEMO_DATE = date(2026, 12, 8)
MAX_BYTES = 2 * 1024 * 1024
logger = logging.getLogger(__name__)


def get_embedder():
    key = os.getenv("OPENAI_API_KEY")
    return OpenAIEmbedder(key) if key else LocalEmbedder()


def make_report(tickets: bytes, releases: bytes, as_of: date, window_days: int = 14) -> Report:
    end = datetime.combine(as_of, time.min, timezone.utc)
    return analyze(read_tickets(tickets), read_releases(releases), get_embedder(), end, days=window_days)


def demo_report() -> Report:
    tickets = read_tickets((ROOT / "demo/tickets.csv").read_bytes())
    releases = read_releases((ROOT / "demo/releases.csv").read_bytes())
    return analyze(tickets, releases, LocalEmbedder(), datetime.combine(DEMO_DATE, time.min, timezone.utc))


@asynccontextmanager
async def lifespan(app: FastAPI):
    url = os.getenv("DATABASE_URL")
    app.state.store = ReportStore(url) if url else None
    if app.state.store:
        app.state.store.initialize()
    yield


app = FastAPI(title="SupportRadar", version="0.1.0", lifespan=lifespan)


def render(request: Request, report: Report | None, as_of: date, error: str = "", status: int = 200):
    return TEMPLATES.TemplateResponse(request=request, name="report.html", context={
        "report": report, "date": as_of.isoformat(), "error": error, "archive": request.app.state.store is not None,
    }, status_code=status)


def read_file(upload: UploadFile) -> bytes:
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("CSV file exceeds 2 MB")
    return data


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    try:
        return render(request, demo_report(), DEMO_DATE)
    except EmbeddingError as error:
        return render(request, None, DEMO_DATE, str(error), 502)


@app.get("/api/demo", response_model=Report)
def demo():
    try:
        return demo_report()
    except EmbeddingError as error:
        raise HTTPException(502, str(error)) from error


def analyze_upload(request: Request, tickets: UploadFile, releases: UploadFile, as_of: date, window_days: int = 14) -> Report:
    report = make_report(read_file(tickets), read_file(releases), as_of, window_days)
    store = request.app.state.store
    if store:
        store.save(report)
    return report


@app.post("/analyze", response_class=HTMLResponse)
def submit(request: Request, tickets: UploadFile = File(...), releases: UploadFile = File(...),
           as_of: date = Form(...), window_days: int = Form(14, ge=1, le=90)):
    try:
        return render(request, analyze_upload(request, tickets, releases, as_of, window_days), as_of)
    except ValueError as error:
        return render(request, None, as_of, str(error), 422)
    except EmbeddingError as error:
        return render(request, None, as_of, str(error), 502)
    except psycopg.Error:
        logger.exception("Unable to save analysis")
        return render(request, None, as_of, "Unable to save analysis", 503)


@app.post("/api/analyze", response_model=Report)
def analyze_api(request: Request, tickets: UploadFile = File(...), releases: UploadFile = File(...),
                as_of: date = Form(...), window_days: int = Form(14, ge=1, le=90)):
    try:
        return analyze_upload(request, tickets, releases, as_of, window_days)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except EmbeddingError as error:
        raise HTTPException(502, str(error)) from error
    except psycopg.Error as error:
        logger.exception("Unable to save analysis")
        raise HTTPException(503, "Unable to save analysis") from error


@app.get("/api/history")
def history(request: Request):
    store = request.app.state.store
    if store is None:
        raise HTTPException(503, "Report archive is not configured")
    try:
        return store.recent()
    except psycopg.Error as error:
        logger.exception("Unable to load archive")
        raise HTTPException(503, "Unable to load archive") from error


@app.get("/api/history/{report_id}", response_model=Report)
def saved_analysis(request: Request, report_id: int):
    store = request.app.state.store
    if store is None:
        raise HTTPException(503, "Report archive is not configured")
    if report_id < 1:
        raise HTTPException(404, "Report not found")
    try:
        report = store.get(report_id)
    except psycopg.Error as error:
        logger.exception("Unable to load archived report")
        raise HTTPException(503, "Unable to load archive") from error
    if report is None:
        raise HTTPException(404, "Report not found")
    return report
