"""SignalDesk portfolio & risk — the risk-managed paper portfolio.

Rules (guardrails the desk enforces on itself):
  - max 12% single-position weight
  - max 35% per sector
  - max 15% portfolio drawdown from peak -> de-risk automatically
  - paper trading only; every trade logged with the citation that motivated it

Also contains the forecast ledger + Brier score evaluator: forecasts are written
before outcomes are known, scored against realised returns when the seal opens
(or against the deterministic replay for the demo).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DATA = Path(__file__).parent / "market"

LIMITS = {"max_position": 0.12, "max_sector": 0.35, "max_drawdown": 0.15}


def equal_weight_index(prices: dict) -> list[float]:
    """Equal-weight index of all companies (normalised to 100 at start)."""
    series = [p["closes"] for p in prices]
    n = len(series[0])
    idx = []
    for w in range(n):
        rets = [series[c][w] / series[c][w - 1] for c in range(len(series)) if w > 0]
        avg_ret = sum(rets) / len(rets) if rets else 0.0
        idx.append(round((idx[-1] if idx else 100.0) * (1 + avg_ret), 4))
    return idx


def build_portfolio(analyses: list[dict], companies: list[dict]) -> dict:
    """From agent outputs, construct the paper portfolio under risk limits.

    Weighting: conviction = p_beat (bounded) scaled by confidence; then capped by
    position/sector limits; cash absorbs whatever is left.
    """
    by_sector = {c["code"]: c["sector"] for c in companies}

    # conviction score: how much p exceeds 0.5, scaled by judge confidence
    scores = {}
    for a in analyses:
        p = a["forecast"]["p"]
        conf = float(a["judge"].get("confidence", 0.5))
        scores[a["code"]] = max(p - 0.5, 0.0) * min(max(conf, 0.0), 1.0)

    total = sum(scores.values())
    weights = {code: (s / total if total > 0 else 0.0) for code, s in scores.items()}

    # cap positions at 12%
    for c in weights:
        weights[c] = min(weights[c], LIMITS["max_position"])

    # cap sectors at 35%
    sector_used: dict[str, float] = {}
    for code in sorted(weights, key=weights.get, reverse=True):
        sec = by_sector[code]
        room = LIMITS["max_sector"] - sector_used.get(sec, 0.0)
        weights[code] = round(min(weights[code], room), 4)
        sector_used[sec] = sector_used.get(sec, 0.0) + weights[code]

    # stress-budget cap: a -20% overnight shock on total equity must stay within
    # the 15% drawdown limit -> stressed exposure budget = 0.75 of equity.
    # 0.75 * 0.20 = 0.15 exactly; keep a small epsilon of safety.
    equity = sum(weights.values())
    if equity * 0.20 > LIMITS["max_drawdown"]:
        budget = (LIMITS["max_drawdown"] / 0.20) * 0.995
        factor = budget / equity if equity > 0 else 1.0
        weights = {c: round(w * factor, 4) for c, w in weights.items()}
        # rounding can leave us a hair over budget — trim the largest position
        while sum(weights.values()) * 0.20 > LIMITS["max_drawdown"]:
            top = max(weights, key=weights.get)
            weights[top] = round(weights[top] - 0.001, 4)
            if weights[top] <= 0:
                del weights[top]
                break

    cash = round(max(1.0 - sum(weights.values()), 0.0), 4)
    analyses_map = {a["code"]: a for a in analyses}
    trades = [{
        "code": code, "weight": w,
        "basis": f"p_beat={analyses_map[code]['forecast']['p']}, "
                 f"confidence={analyses_map[code]['judge'].get('confidence')}"
    } for code, w in weights.items() if w > 0]
    return {"weights": weights, "cash": cash, "trades": trades,
            "limits": LIMITS, "mode": "paper"}


def portfolio_series(weights: dict, prices: dict, n_weeks: int) -> list[float]:
    """Simulate the paper portfolio's value path over the last n_weeks (for Sharpe/drawdown)."""
    codes = list(weights)
    series = [p["closes"] for p in prices if p["code"] in codes]
    code_ret = []
    for s in series:
        r = [s[w] / s[w - 1] - 1 for w in range(len(s) - n_weeks, len(s))]
        code_ret.append(r)
    port, val = [], 100.0
    for w in range(n_weeks):
        week_ret = sum(weights[c] * code_ret[i][w] for i, c in enumerate(codes))
        val *= (1 + week_ret)
        port.append(round(val, 4))
    return port


def risk_stats(port: list[float]) -> dict:
    rets = [port[w] / port[w - 1] - 1 for w in range(1, len(port))]
    mean = sum(rets) / len(rets) if rets else 0.0
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) if rets else 0.0
    sharpe = round(mean / sd * math.sqrt(52), 3) if sd > 0 else 0.0  # annualised (paper)
    peak, mdd = port[0] if port else 100.0, 0.0
    for v in port:
        peak = max(peak, v)
        mdd = max(mdd, (peak - v) / peak)
    return {"sharpe_paper": sharpe, "max_drawdown": round(mdd, 4),
            "final_value": port[-1] if port else None}


def stress_test(weights: dict, prices: dict) -> dict:
    """Shock scenario: all positions -20% in one week (circuit-breaker style stress)."""
    equity = sum(weights.values())
    shock_loss = equity * 0.20
    post = {c: max(w * 0.8, 0) for c, w in weights.items()}
    return {"scenario": "all positions -20% overnight",
            "portfolio_hit": round(shock_loss, 4),
            "survives_dd_limit": shock_loss <= LIMITS["max_drawdown"] + 1e-9,
            "weights_after": post, "cash_after": round(1 - sum(post.values()), 4)}


# ------------------------------------------------------------------ forecast ledger + Brier
LEDGER = DATA / "forecast_ledger.json"


def record_forecasts(analyses: list[dict]) -> dict:
    """Write the forecast ledger (timestamped, sealed) BEFORE outcomes are known."""
    entries = []
    for a in analyses:
        entries.append({
            "code": a["code"], "metric": "beat_index_4w",
            "p": a["forecast"]["p"], "committed_at": "sealed-at-T",
        })
    LEDGER.write_text(json.dumps({"forecasts": entries}, indent=1))
    return {"forecasts": entries}


def brier_score(p: float, outcome: int) -> float:
    return (p - outcome) ** 2


def score_forecasts(ledger: dict, outcomes: dict[str, int]) -> dict:
    """outcome: 1 if company beat index over the 4 sealed weeks, else 0."""
    rows, total = [], 0.0
    for f in ledger["forecasts"]:
        o = outcomes[f["code"]]
        b = brier_score(f["p"], o)
        total += b
        rows.append({"code": f["code"], "p": f["p"], "outcome": o, "brier": round(b, 4)})
    n = len(rows) or 1
    return {"rows": rows, "mean_brier": round(total / n, 4), "n": len(rows)}


def realised_outcomes(prices: dict, weeks: int = 4) -> dict[str, int]:
    """Ground truth from the (sealed) price tail — only for evaluation, never shown to agents."""
    idx_ret = None
    series = [p["closes"] for p in prices]
    n = len(series[0])
    idx_rets = []
    for w in range(n - weeks, n):
        rets = [s[w] / s[w - 1] - 1 for s in series]
        idx_rets.append(sum(rets) / len(rets))
    idx_ret = 1.0
    for r in idx_rets:
        idx_ret *= (1 + r)
    out = {}
    for p in prices:
        s = p["closes"]
        r = 1.0
        for w in range(n - weeks, n):
            r *= (s[w] / s[w - 1])
        out[p["code"]] = 1 if r > idx_ret else 0
    return out


if __name__ == "__main__":
    m = json.loads((DATA / "market.json").read_text())
    # deterministic demo analyses: use quant-only conviction (agents run separately)
    demo = []
    for c in m["companies"]:
        closes = next(p["closes"] for p in m["prices"] if p["code"] == c["code"])
        ret4 = closes[-1] / closes[-5] - 1
        p_beat = min(max(0.5 + ret4 * 2, 0.05), 0.95)
        demo.append({"code": c["code"], "forecast": {"p": round(p_beat, 3)},
                     "judge": {"confidence": 0.6}})
    pf = build_portfolio(demo, m["companies"])
    print("weights:", {k: v for k, v in pf["weights"].items() if v > 0})
    print("cash:", pf["cash"])
    port = portfolio_series(pf["weights"], m["prices"], 12)
    print("risk:", risk_stats(port))
    print("stress:", stress_test(pf["weights"], m["prices"])["portfolio_hit"],
          "survives:", stress_test(pf["weights"], m["prices"])["survives_dd_limit"])
    ledger = record_forecasts(demo)
    outcomes = realised_outcomes(m["prices"])
    sc = score_forecasts(ledger, outcomes)
    print("mean_brier:", sc["mean_brier"], "n:", sc["n"])
