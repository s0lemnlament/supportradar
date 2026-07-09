# SupportRadar

Support teams often see a regression before product teams can quantify it. SupportRadar groups related customer complaints, flags increases in volume, and generates evidence packets for engineering triage. It compares two consecutive time windows and links each emerging issue to a nearby product release.

## Run the demo

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are required.

```sh
uv sync --frozen
uv run uvicorn supportradar.app:app
```

Open <http://127.0.0.1:8000/>. The bundled CSVs are synthetic. No API key or database is required for the local demo. Upload your own support and release CSVs in the browser or use the FastAPI endpoints.

```sh
curl -s http://127.0.0.1:8000/api/demo
curl -s -X POST http://127.0.0.1:8000/api/analyze \
  -F tickets=@demo/tickets.csv -F releases=@demo/releases.csv \
  -F as_of=2026-12-08
```

The bundled incident contains a duplicate-card-charge cluster of five complaints in the current window and one in the preceding window, with a maximum severity of five. It receives priority 50 and is flagged as a spike. Release `v2.14.0` occurred shortly before the first current complaint and appears in the evidence packet.

The `/docs` endpoint provides the OpenAPI interface. Set `window_days` (1–90, default 14) on the upload form or multipart API to compare shorter or longer periods. The bundled demo always uses the offline lexical embedder.

## Input files

Ticket CSV header: `id,created_at,severity,text`. IDs must be unique, dates require an RFC3339 timezone, severity is an integer from 1 to 5. Release CSV header: `version,date,notes` (unique version, RFC3339 date). The analysis end is exclusive and all dates are normalized to UTC.

## How it works

1. Parse and validate both CSV exports using Pydantic.
2. Embed ticket descriptions from the current and preceding comparison windows (14 days by default).
3. Normalize embeddings and compute pairwise cosine similarities in NumPy. Cluster using greedy complete-link similarity to prevent chains of loosely related tickets merging.
4. Rank by current count × maximum severity, doubled for a spike. A spike requires three or more current tickets and at least twice the baseline volume.
5. Attach the latest release within three days before the earliest current complaint as a review candidate.
6. Produce a structured task, counts and source ticket IDs for an engineer.

The default local embedding uses hashed words and a small set of explicit aliases. For semantic similarity beyond the deterministic fixtures, configure `OPENAI_API_KEY` before starting the application. This sends ticket text to OpenAI using `text-embedding-3-small`; only use approved data. The provider mode uses a clustering threshold of 0.70, while the local mode uses 0.55. Counts, scores and release associations use deterministic calculations.

## Optional report archive

To retain analysis history for product retrospectives, start PostgreSQL and set `DATABASE_URL` before running the application. The archive stores submitted reports and their evidence as JSONB. The web dashboard links to the latest 20 saved reports at `/api/history`. Retrieve a single saved report with `GET /api/history/{id}`.

```sh
docker compose up -d
export DATABASE_URL=postgres://radar:local-dev-only@localhost:5544/support_radar
uv run uvicorn supportradar.app:app
```

The local database contains customer text if you upload real exports. Keep it private and follow your retention policy.

## Tests

```sh
uv run pytest -q
```

## Limitations

The MVP accepts CSV batches of up to 2,000 tickets and computes similarities in memory. There is no live helpdesk connector or multi-user access. Release association is temporal correlation and requires manual verification. Clustering thresholds and severity scores should be calibrated on representative support exports. The real embedding adapter is covered with a mock HTTP provider; the bundled demo runs locally.
