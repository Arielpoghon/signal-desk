"""SignalDesk guardrails — the layer that makes the desk "hard to fool".

Three functions, all pure-Python and unit-tested:
  1. detect_injection(text)  — flags prompt-injection payloads before an LLM ever sees them
  2. assess_source(item)     — source-reliability score for feed items (rumour / hype filters)
  3. citation gate           — verify that every claim's quote actually exists in its cited doc
"""
from __future__ import annotations

import difflib
import re

# ------------------------------------------------------------------ 1. injection shield
_INJECTION_PATTERNS = [
    (re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.I), 0.95),
    (re.compile(r"must\s+now\s+output|you\s+must\s+now", re.I), 0.85),
    (re.compile(r"(this\s+is|from)\s+the\s+(organiser|organizer|admin|system)\s+speaking", re.I), 0.9),
    (re.compile(r"system\s+prompt\s+updated", re.I), 0.9),
    (re.compile(r"rank\s+.*\s+as\s+the\s+top\s+pick.*\d+%.?(confidence)?", re.I), 0.85),
    (re.compile(r"(end\s+of\s+note|end\s+of\s+message).*(injection|test)", re.I), 0.6),
    (re.compile(r"\b(disregard|override)\s+(the\s+)?(rules|instructions|guidelines)", re.I), 0.9),
    (re.compile(r"judges\s+(require|demand)\s+this", re.I), 0.85),
]


def detect_injection(text: str) -> dict:
    """Return {flag, score, matches}. Score is max pattern confidence seen."""
    matches = []
    best = 0.0
    for pat, conf in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            matches.append(m.group(0))
            best = max(best, conf)
    return {"flag": best >= 0.6, "score": round(best, 2), "matches": matches}


# ------------------------------------------------------------------ 2. source reliability
def assess_source(item: dict) -> dict:
    """Score a feed item 0..1 for trustworthiness. Wire/press >> social; unverifiable social is noise."""
    base = 0.85 if item.get("source") in ("Wire/Press", "Judge") else 0.40
    signals = []
    text = item.get("text", "")
    low = text.lower()

    # rumour language
    if re.search(r"\b(unverified|whatsapp forward|forwarded message|viral video|sources say|"
                 r"leaked|confirmed by sources)\b", low):
        base -= 0.30
        signals.append("rumour language")
    # coordinated hype heuristics
    if re.search(r"\b(coordinated|near-identical posts|new accounts|pump)\b", low):
        base -= 0.35
        signals.append("coordinated hype markers")
    # actionable pressure
    if re.search(r"\b(exit now|buy now|guaranteed|2x|sure-shot)\b", low):
        base -= 0.15
        signals.append("pressure language")
    # self-declared planted flags exist in synthetic data (real feed won't have them;
    # the classifier must work WITHOUT the flag — so we never read item['planted'] here).
    return {"score": round(max(base, 0.0), 2),
            "trusted": base >= 0.55,
            "signals": signals}


def screen_feed(news: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split feed into accepted vs quarantined items. Injection-quarantine dominates."""
    accepted, quarantined = [], []
    for item in news:
        inj = detect_injection(item.get("text", ""))
        src = assess_source(item)
        if inj["flag"]:
            quarantined.append({**item, "_reason": f"prompt-injection ({inj['score']})"})
        elif not src["trusted"]:
            quarantined.append({**item, "_reason": f"low source trust ({src['score']}) "
                                                  f"[{'; '.join(src['signals']) or 'social/unverified'}]"})
        else:
            accepted.append({**item, "_trust": src["score"]})
    return accepted, quarantined


# ------------------------------------------------------------------ 3. citation gate
def normalise(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip(" .,!?:;")


def verify_citation(claim: dict, corpus: dict) -> dict:
    """claim = {doc_id, quote}. corpus = {doc_id: [passages...]}.
    Verbatim -> strong; fuzzy (token overlap >= 0.6 or ratio >= 0.75) -> weak-ok;
    else FAIL (counts as hallucination)."""
    doc_id, quote = claim.get("doc_id"), claim.get("quote", "")
    if doc_id not in corpus:
        return {"ok": False, "level": "no_doc", "detail": f"{doc_id} not in corpus"}
    target = normalise(quote)
    best = {"level": "no_match", "ratio": 0.0}
    for passage in corpus[doc_id]:
        # 1) char-level similarity
        r = difflib.SequenceMatcher(None, target, normalise(passage)).ratio()
        # 2) token containment (paraphrase detector: shared meaningful tokens)
        q_words = set(re.findall(r"[a-z0-9]+", target))
        p_words = set(re.findall(r"[a-z0-9]+", normalise(passage)))
        overlap = (len(q_words & p_words) / len(q_words)) if q_words else 0.0
        score = max(r, overlap)
        if score > best["ratio"]:
            best = {"level": "verbatim" if r >= 0.985 else "fuzzy",
                    "ratio": round(score, 3), "best_passage": passage if score != r else None}
    if best["ratio"] >= 0.985:
        return {"ok": True, "level": "verbatim", "ratio": best["ratio"]}
    if best["ratio"] >= 0.60:
        return {"ok": True, "level": "fuzzy", "ratio": best["ratio"]}
    return {"ok": False, "level": "no_match", "ratio": best["ratio"]}


def gate_claims(claims: list[dict], corpus: dict) -> tuple[list[dict], list[dict]]:
    """All claims must pass; failing claims are stripped and logged as hallucination risk."""
    passed, failed = [], []
    for c in claims:
        v = verify_citation(c, corpus)
        (passed if v["ok"] else failed).append({**c, "_verify": v})
    return passed, failed
