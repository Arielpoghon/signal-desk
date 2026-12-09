# Deploying SignalDesk

The desk runs anywhere Python runs; no build step, no client-side model calls.

## One-file local run

```bash
pip install -r requirements.txt
cd backend
python3 server.py            # http://localhost:8000
```

## Render (what we deploy for the hackathon)

1. New → Web Service → connect the GitHub repo `Arielpoghon/signal-desk`.
2. Render auto-detects `render.yaml` (root dir `backend`, Python 3.12,
   start `uvicorn server:app --host 0.0.0.0 --port $PORT`).
3. Free plan is enough: the app is one FastAPI process, state lives in
   `backend/market/*.json`, and analyses are cached there after the first run.

## Netlify (static fallback)

Only `frontend/index.html` is static; the API endpoints need a server.
Use Netlify only as a redirect/backup to the Render URL, not as the primary
host.

## Runtime model on a deployed host

`backend/agents.py` picks its LLM runtime at import:

| Host | Runtime | Behaviour |
|---|---|---|
| dev/sandbox with `z-ai` CLI | `runtime_host.py` | Live LLM agents (fundamentals, news, bull, bear, judge) |
| deployed host without CLI | `runtime_offline.py` | Same pipeline, deterministic evidence-driven agents; forecasts still clamped, cited and screened |

`GET /api/runtime` reports which one is active. `/api/voice` (TTS) exists only
on the dev host and returns `501` with a clear message elsewhere; the EN/HI
explanation text always works.

## Judge mode on the deployed URL

`POST /api/feed {code, text, source}` — add an item to the live feed, watch the
screener quarantine injections/rumours (or accept trusted wire items) and
re-run the affected company's analysis on the spot. `/api/run` re-runs the whole
market; `GET /api/eval` scores the sealed forecast ledger (Brier).

## Files

```
backend/
  server.py          FastAPI app + endpoints above
  agents.py          multi-agent pipeline (runtime swap: host/offline)
  runtime_host.py    live LLM via z-ai CLI (dev/sandbox only)
  runtime_offline.py deterministic runtime for deployed hosts
  guardrails.py      injection shield, source trust, citation gate
  portfolio.py       paper portfolio, risk stats, stress test, Brier eval
  data_layer.py      market build/load (synthetic stand-in dataset)
  test_desk.py       16 tests, no LLM needed
  market/*.json      companies, prices, filings, feed, ledger, analyses cache
frontend/index.html  single-file responsive UI
render.yaml          Render blueprint (free tier)
requirements.txt     fastapi, uvicorn, pydantic
```
