"""SignalDesk API — FastAPI server wiring the research desk together.

Endpoints:
  GET  /api/market          — companies, screened feed, quarantined items
  GET  /api/analyses        — cached per-company agent runs (forecasts, debates, citations)
  POST /api/run             — run the full desk over the market (agents + portfolio + ledger)
  POST /api/feed            — JUDGE MODE: add a live feed item, re-run screening + the company analysis
  GET  /api/portfolio       — paper portfolio, risk stats, stress test
  GET  /api/eval            — Brier evaluation against the sealed tail (demo mode)
  POST /api/explain         — plain-language + Hindi explanation of a company thesis
  POST /api/voice           — TTS audio for the explanation (bonus: voice output)
  GET  /api/health          — liveness

Caching: analyses are memoised per (code, feed-fingerprint) so a judge adding a feed
item triggers exactly the affected company's re-analysis, keeping demo latency low.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import agents
import portfolio as pf
from data_layer import load_market

MARKET = load_market()
app = FastAPI(title="SignalDesk", version="0.1.0")


@app.middleware("http")
async def security_headers(request, call_next):
    """Baseline security headers on every response (OWASP secure headers)."""
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
    )
    return resp

from fastapi.responses import FileResponse  # noqa: E402
# repo layout: backend/server.py -> ../frontend/index.html
# render.yaml rootDir=backend: service.py still sits under repo root -> same ../frontend
FRONTEND = Path(__file__).parent.parent / "frontend" / "index.html"
if not FRONTEND.exists():  # flat deploy layout: everything in one directory
    FRONTEND = Path(__file__).parent / "frontend" / "index.html"


@app.get("/")
def index():
    return FileResponse(FRONTEND, media_type="text/html")
_cache: dict = {"analyses": {}, "fingerprint": None, "feed": None}

ANALYSES_FILE = Path(__file__).parent / "market" / "analyses_cache.json"


def feed_fingerprint() -> str:
    return "|".join(sorted(n["doc_id"] for n in _cache["feed"]))


def reset_feed():
    _cache["feed"] = list(MARKET["news"])


def _load_cache():
    if ANALYSES_FILE.exists():
        try:
            _cache["analyses"] = json.loads(ANALYSES_FILE.read_text())
        except json.JSONDecodeError:
            _cache["analyses"] = {}


def _save_cache():
    ANALYSES_FILE.parent.mkdir(exist_ok=True)
    ANALYSES_FILE.write_text(json.dumps(_cache["analyses"], indent=1))


_load_cache()
reset_feed()
# seed the fingerprint so the shipped analyses_cache.json stays valid on boot:
# the cache was recorded against exactly the market's own feed, so matching it
# here means a fresh deploy serves all 12 cached analyses instantly and a
# judge's added feed item re-runs only the affected company.
if _cache["analyses"]:
    _cache["fingerprint"] = feed_fingerprint()


def analyses_for(codes: list[str]) -> list[dict]:
    """Run agents per company with memoisation keyed by feed fingerprint."""
    fp = feed_fingerprint()
    if _cache["fingerprint"] != fp:
        _cache["analyses"] = {}
        _cache["fingerprint"] = fp
    out = []
    for c in codes:
        if c not in _cache["analyses"]:
            _cache["analyses"][c] = agents.run_agents_for(c, _market_with_feed())
            _save_cache()
        out.append(_cache["analyses"][c])
    return out


def _market_with_feed() -> dict:
    m = dict(MARKET)
    m["news"] = _cache["feed"]
    return m


def corpus_map() -> dict:
    c: dict[str, list[str]] = {}
    for f in MARKET["filings"]:
        c[f["doc_id"]] = f["passages"]
    for n in _cache["feed"]:
        c[n["doc_id"]] = [n["text"]]
    for m in MARKET["macro"]:
        c[m["doc_id"]] = [m["text"]]
    return c


class FeedItem(BaseModel):
    code: str = "A01"
    text: str
    source: str = "Judge"

    # input validation: cap sizes so a judge hammering the endpoint can't
    # bloat memory or push megabyte payloads into the LLM prompt
    @classmethod
    def validate_size(cls, text: str) -> str:
        if len(text) > 2000:
            raise ValueError("feed text too long (max 2000 chars)")
        return text


# naive per-process rate limiter (demo grade): 30 POSTs / minute
_rate_window: list[float] = []
_RATE_LIMIT = 30


def _rate_limit_ok() -> bool:
    now = time.time()
    while _rate_window and now - _rate_window[0] > 60:
        _rate_window.pop(0)
    if len(_rate_window) >= _RATE_LIMIT:
        return False
    _rate_window.append(now)
    return True


@app.get("/api/health")
def health():
    return {"ok": True, "ts": time.time(), "runtime": agents.RUNTIME}


@app.get("/api/runtime")
def runtime_info():
    return {"runtime": agents.RUNTIME,
            "note": "live LLM (z-ai CLI)" if agents.RUNTIME == "host" else
                    "deterministic offline runtime (no model access on this host)"}


@app.get("/api/market")
def market_info():
    accepted, quarantined = agents.screen_feed(_cache["feed"])
    return {
        "companies": MARKET["companies"],
        "accepted_feed": [{k: v for k, v in n.items() if not k.startswith("_")} for n in accepted],
        "quarantined": [{"doc_id": q["doc_id"], "code": q.get("code"), "text": q["text"],
                         "reason": q["_reason"]} for q in quarantined],
        "macro": MARKET["macro"],
        "meta": MARKET["meta"],
    }


@app.post("/api/run")
def run_desk():
    t0 = time.time()
    codes = [c["code"] for c in MARKET["companies"]]
    analyses = analyses_for(codes)
    port = pf.build_portfolio(analyses, MARKET["companies"])
    port_series = pf.portfolio_series(port["weights"], MARKET["prices"], 12)
    risk = pf.risk_stats(port_series)
    stress = pf.stress_test(port["weights"], MARKET["prices"])
    pf.record_forecasts(analyses)
    return {"analyses": analyses, "portfolio": port, "risk": risk,
            "stress": stress, "elapsed_s": round(time.time() - t0, 1)}


@app.get("/api/analyses")
def get_analyses():
    return {"analyses": list(_cache["analyses"].values()) or None,
            "note": "POST /api/run to populate" if not _cache["analyses"] else ""}


@app.get("/api/portfolio")
def get_portfolio():
    analyses = list(_cache["analyses"].values())
    if not analyses:
        return {"note": "run /api/run first"}
    port = pf.build_portfolio(analyses, MARKET["companies"])
    series = pf.portfolio_series(port["weights"], MARKET["prices"], 12)
    return {"portfolio": port, "risk": pf.risk_stats(series),
            "stress": pf.stress_test(port["weights"], MARKET["prices"])}


@app.post("/api/feed")
def add_feed(item: FeedItem):
    """Judge mode: inject a live feed item and re-run the affected company's analysis."""
    if not _rate_limit_ok():
        return JSONResponse({"error": "rate limit: max 30 feed submissions per minute"}, status_code=429)
    if len(item.text) > 2000 or len(item.code) > 8:
        return JSONResponse({"error": "feed item too large (text ≤2000 chars, code ≤8)"}, status_code=422)
    doc_id = f"JUDGE-{int(time.time())}"
    entry = {"doc_id": doc_id, "code": item.code, "kind": "social",
             "week": MARKET["meta"]["T"], "sentiment": 0.5,
             "source": item.source, "text": f"Company {item.code}: {item.text}"}
    _cache["feed"].append(entry)
    screening = agents.screen_feed([entry])[0] or agents.screen_feed([entry])[1]
    screened = agents.screen_feed([entry])
    accepted = screened[0]
    quarantined = screened[1]
    # re-run analysis for the affected company only (fast live demo)
    analysis = None
    if accepted:
        fp_old = _cache["fingerprint"]
        _cache["fingerprint"] = None  # force re-run
        analysis = analyses_for([item.code])[0]
        _cache["fingerprint"] = fp_old  # restore (other companies stay cached)
    return {"added": entry, "accepted": bool(accepted),
            "screen": {"verdict": "accepted" if accepted else "quarantined",
                       "reason": quarantined[0]["_reason"] if quarantined else "trusted source"},
            "reanalysis": analysis}


@app.get("/api/eval")
def evaluate():
    ledger = json.loads(pf.LEDGER.read_text()) if pf.LEDGER.exists() else {"forecasts": []}
    if not ledger["forecasts"]:
        return {"note": "no forecasts committed yet — POST /api/run first"}
    outcomes = pf.realised_outcomes(MARKET["prices"])
    return pf.score_forecasts(ledger, outcomes)


class ExplainReq(BaseModel):
    code: str
    lang: str = "en"  # en | hi


@app.post("/api/explain")
def explain(req: ExplainReq):
    a = _cache["analyses"].get(req.code)
    if not a:
        return JSONResponse(status_code=404, content={"error": "run /api/run first, then retry"})
    if req.lang == "hi":
        sys_p = ("आप एक सरल हिंदी वित्त समझाने वाले सहायक हैं। दिए गए शोध को पहली बार निवेश करने "
                 "वाले व्यक्ति के लिए 5 छोटे वाक्यों में समझाइए। जोखिम का जिक्र अवश्य करें।")
        ask = (f"कंपनी {req.code} की थीसिस: {a['judge'].get('thesis', '')}। "
               f"पूर्वानुमान: index को {a['forecast']['p']*100}% संभावना से हराना (4 सप्ताह)। "
               "सीधा उत्तर दें, कोई सलाह नहीं।")
    else:
        sys_p = ("You explain finance to first-time investors in plain language. 5 short sentences. "
                 "Always include one sentence of risk. Never give advice; education only.")
        ask = (f"Company {req.code} thesis: {a['judge'].get('thesis', '')}. "
               f"Forecast: {a['forecast']['p']*100:.0f}% probability of beating the index in 4 weeks. "
               "Include the risk disclosure sentence.")
    out = agents.llm(sys_p, ask, json_mode=False)
    return {"code": req.code, "lang": req.lang, "text": out}


@app.post("/api/voice")
def voice(req: ExplainReq):
    """TTS the explanation (Hindi bonus). Only on hosts that ship the z-ai CLI;
    deployed hosts get the explanation text and a 501 with a clear reason."""
    if agents.RUNTIME != "host":
        return JSONResponse(status_code=501, content={
            "error": "voice output needs the dev host's TTS runtime; deployed host serves "
                     "the explanation text (EN/HI) instead"})
    exp = explain(req)
    text = exp.get("text", "") if isinstance(exp, dict) else str(exp)
    text = str(text)[:1000]
    out_wav = Path("/tmp/signaldesk_voice.wav")
    try:
        subprocess.run(["z-ai", "tts", "--input", text, "--output", str(out_wav)],
                      capture_output=True, timeout=120)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"error": f"tts failed: {e}"})
    if not out_wav.exists():
        return JSONResponse(status_code=500, content={"error": "tts produced no file"})
    return FileResponse(out_wav, media_type="audio/wav", filename="explanation.wav")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
