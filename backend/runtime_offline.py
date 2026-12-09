"""SignalDesk offline runtime — deterministic agents for hosts with no LLM access.

Deployment reality: on a free-tier host there is no `z-ai` CLI and no model
endpoint, but judges still need "add a feed item, re-run the analysis" to work
LIVE. So the desk here runs on a rule-based runtime that walks the exact same
pipeline as the LLM version (fundamentals -> news -> bull/bear debate -> judge)
using ONLY the same screened, cited evidence — every claim still carries a
doc_id and a verbatim quote, so the citation gate keeps enforcing honesty.

It is intentionally conservative: forecasts come from evidence strength that is
computed, not vibes, and are clamped to [0.05, 0.95]. The LLM runtime produces
richer prose; this one guarantees the demo works anywhere.

`llm(system, user, json_mode)` mirrors runtime_host.llm's signature so
agents.py can swap the two freely.
"""
from __future__ import annotations

import json
import re

# ------------------------------------------------------------------ evidence extraction
_STOPWORDS = set("the a an is are was were be been of to in on for and or but with by "
                 "at as this that it its from will has have had not no than more most "
                 "over under up down out about into after before during".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 25]


def _pick_quote(passage: str) -> str:
    """Shortest verbatim substring that still looks like a claim."""
    sents = _sentences(passage)
    return min(sents, key=len) if sents else passage[:180]


def _positive_words(text: str) -> int:
    return len(re.findall(r"\b(grew?|growth|beat|record|strong|rose|gain|higher|"
                           r"improved|expands|surplus|upgrade|up|profit|efficient|"
                           r"resilient|diversif)\w*", text.lower()))


def _negative_words(text: str) -> int:
    return len(re.findall(r"\b(fell?|decline|weak|loss|down|lower|shortfall|"
                           r"pressure|fraud|probe|concern|slow|risk|misses|"
                           r"cut|write-?off|adverse)\w*", text.lower()))


# ------------------------------------------------------------------ the runtime
def llm(system: str, user: str, json_mode: bool = True, retries: int = 1) -> str:
    """Route by which agent is speaking (recognised from its system prompt)."""
    if "fundamental research agent" in system:
        return _fundamentals(user)
    if "news & sentiment agent" in system:
        return _news(user)
    if "bull advocate" in system:
        return _bull(user)
    if "bear advocate" in system:
        return _bear(user)
    if "judge of a research debate" in system:
        return _judge(user)
    # explainers (plain-language / Hindi) — short, safe, deterministic
    if "हिंदी" in system:
        return ("कंपनी की ताकत और कमज़ोरी दोनों देखी गईं। डेटा पर आधारित एक संभावना दी गई है, "
                "कोई भी भविष्यवाणी पक्की नहीं होती। यह शोध और शिक्षा के लिए है, निवेश की सलाह नहीं। "
                "जोखिम हमेशा रहता है — सोच-समझ कर निर्णय लें।")
    return ("The desk weighed cited evidence from filings, screened news and computed "
            "quantitative stats, debated bull against bear, and committed a probability "
            "forecast. This is research and education, not investment advice; outcomes "
            "are uncertain and paper trading carries no promise of returns.")


def _extract_blocks(user: str) -> dict:
    """Split the evidence pack into filings / news / quant / quarantine sections."""
    blocks = {}
    for key, marker in (("filings", "Filing excerpts:"), ("news", "Accepted news:"),
                        ("macro", "Macro events:"), ("quant", "Quant (computed, not modelled):")):
        if marker in user:
            seg = user.split(marker, 1)[1]
            for nxt in ("Accepted news:", "Macro events:", "Quarantined items",
                        "Fundamental claims:", "News drivers:", "Bull case:", "Bear case:",
                        "Quant (computed, not modelled):", "Return JSON"):
                if nxt in seg:
                    seg = seg.split(nxt, 1)[0]
            blocks[key] = seg.strip()
    return blocks


def _claims_from_text(text: str, doc_prefix: str = "", limit: int = 4) -> list[dict]:
    """Build cited claims from `[doc_id] passage` formatted evidence."""
    claims = []
    for m in re.finditer(r"\[([A-Z][A-Z0-9-]*)\]\s*(.+?)(?=\n\[|\Z)", text, re.S):
        doc_id, passage = m.group(1), m.group(2).strip()
        quote = _pick_quote(passage)
        if quote and len(_tokens(quote)) >= 3:
            claims.append({"fact": quote[:160], "doc_id": doc_id, "quote": quote})
        if len(claims) >= limit:
            break
    return claims


def _fundamentals(user: str) -> str:
    blocks = _extract_blocks(user)
    claims = _claims_from_text(blocks.get("filings", ""))
    return _json({"summary": "Fundamentals agent extracted the strongest cited facts from the "
                             "provided filing excerpts." if claims else
                             "No filing evidence was available for this company.",
                  "claims": claims})


def _news(user: str) -> str:
    blocks = _extract_blocks(user)
    text = (blocks.get("news", "") + "\n" + blocks.get("macro", "")).strip()
    items = re.findall(r"\[([A-Z0-9-]+)\]", text)
    pos, neg = _positive_words(text), _negative_words(text)
    sent = 0.5 + (pos - neg) * 0.04
    sent = min(max(sent, 0.15), 0.85)
    drivers = [{"point": _pick_quote(seg if (seg := _seg_after(text, d)) else text),
                "doc_id": d} for d in items[:4]]
    return _json({"sentiment": round(sent, 2),
                  "drivers": [{"point": p["point"][:140], "doc_id": p["doc_id"]}
                              for p in drivers]})


def _seg_after(text: str, doc_id: str) -> str:
    m = re.search(rf"\[{re.escape(doc_id)}\]\s*(.+?)(?=\n\[|\Z)", text, re.S)
    return m.group(1).strip() if m else ""


def _bull(user: str) -> str:
    """Debate context carries claims as JSON; parse them, else fall back to text."""
    claims = _claims_from_json(user) or _claims_from_text(
        _extract_blocks(user).get("filings", ""), limit=3)
    return _json({"points": [{"point": ("Positive cited evidence: " + c["fact"][:120])
                              if _positive_words(c["fact"]) >= _negative_words(c["fact"])
                              else ("Least-weak cited support available: " + c["fact"][:120]),
                              "doc_id": c["doc_id"]} for c in claims]})


def _bear(user: str) -> str:
    claims = _claims_from_json(user) or _claims_from_text(
        _extract_blocks(user).get("filings", ""), limit=3)
    return _json({"points": [{"point": ("Risk flagged in cited evidence: " + c["fact"][:120])
                              if _negative_words(c["fact"]) > 0
                              else ("Uncertainty remains in cited evidence: " + c["fact"][:120]),
                              "doc_id": c["doc_id"]} for c in claims]})


def _claims_from_json(user: str) -> list[dict]:
    """Extract {'fact'/'point', 'doc_id', 'quote'} dicts from the debate context."""
    out = []
    for m in re.finditer(r"\{[^{}]*?\"(?:fact|point)\"[^{}]*?\}", user):
        try:
            obj = json.loads(m.group(0).replace("'", '"'))
        except Exception:  # noqa: BLE001
            continue
        doc_id = obj.get("doc_id")
        if isinstance(doc_id, str) and re.match(r"^[A-Z][A-Z0-9-]*$", doc_id):
            out.append({"fact": str(obj.get("fact") or obj.get("point") or "")[:160],
                         "doc_id": doc_id, "quote": str(obj.get("quote") or "")[:180]})
    return [c for c in out if c["fact"]][:3]


def _judge(user: str) -> str:
    """Deterministic forecast from quant + sentiment evidence, clamped, never certain."""
    blocks = _extract_blocks(user)
    ret = _float_after(blocks.get("quant", ""), "'ret_8w':") or 0.0
    vol = _float_after(blocks.get("quant", ""), "'vol_8w':") or 0.0
    sent = 0.5
    m = re.search(r"'sentiment':\s*([0-9.]+)", user)
    if m:
        sent = float(m.group(1))
    pos, neg = _positive_words(user), _negative_words(user)
    # signal blend: 8w return (trend), sentiment (screened news), word balance
    signal = 0.35 * min(max(ret / 0.08, -1), 1) + 0.45 * (2 * sent - 1) + 0.20 * min(max((pos - neg) / 8, -1), 1)
    # volatility discount: uncertain companies never get confident forecasts
    shrink = 1.0 / (1.0 + 6.0 * vol)
    p = 0.5 + 0.45 * signal * shrink
    p = min(max(round(p, 3), 0.05), 0.95)
    claims = (_claims_from_json(user)
              or _claims_from_text(blocks.get("filings", blocks.get("news", "")), limit=3))
    key_facts = [{"fact": c["fact"][:120], "doc_id": c["doc_id"], "quote": c["quote"]}
                 for c in claims]
    stance = "constructive" if p > 0.55 else "cautious" if p < 0.45 else "balanced"
    return _json({
        "p_beat": p,
        "thesis": (f"Weighed the cited bull and bear evidence with the computed 8-week "
                   f"trend and volatility: the desk's stance is {stance} — probability "
                   f"{round(p * 100)}% of beating the index over 4 weeks. Volatility "
                   f"discounts the confidence; the forecast is committed to the sealed "
                   f"ledger and scored later against what actually happened."),
        "key_facts": key_facts,
        "confidence": round(min(0.35 + 0.5 * shrink, 0.9), 2),
    })


def _float_after(text: str, key: str) -> float | None:
    m = re.search(re.escape(key) + r"\s*(-?[0-9.]+)", text)
    return float(m.group(1)) if m else None


def _json(obj) -> str:
    return json.dumps(obj)

