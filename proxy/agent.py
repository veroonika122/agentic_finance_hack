"""Claude tool-use loop that picks proxies. The model chooses tools and ordering;
hard guardrails (proxy/guardrails.py) run in Python afterwards, and every step is
logged to MongoDB proxy_decisions. Deterministic fallback if the API fails / no key."""
import json
import os

from dotenv import load_dotenv

from proxy import audit
from proxy.guardrails import enforce
from proxy.tools import TOOL_SCHEMAS, ToolBox

load_dotenv(".env")

MODEL = "claude-sonnet-5-5"
MAX_TURNS = 12

SYSTEM = """You are a quantitative research agent helping a portfolio manager backfill missing price history.
Goal: for ONE target holding, return the 10 best proxies, ranked, each with a one-line reason.

Rules (also enforced in code after you answer, so don't try to bend them):
- Proxies must be in the target's sector (broad-market ETFs are allowed only as one labeled fallback).
- Include at least one of each type: peer, sector_etf, thematic_etf, broad_market, blend.
- Don't pad the list with near-duplicates (correlation >0.95 with an earlier pick is dropped).
- Blend legs are capped at 80%.
- Confidence must reflect evidence: correlation, tracking error, overlap length. For a private target
  there is no price overlap: rank on business similarity alone, say so in each reason, keep confidence low.
- Only cite URLs that web_research actually returned.

Suggested workflow: find_candidates -> get_stats on the most plausible candidates (prefer same industry)
-> web_research when the business is unclear (private/new) -> fit_blend on 1-2 promising pairs
-> run_backtest on your top choice -> submit_ranking. Be efficient; you have a limited number of turns."""


def _summ(x, n=300):
    s = json.dumps(x, default=str)
    return s if len(s) <= n else s[:n] + "…"


def run_agent(target: str, info: dict, force_fallback: bool = False) -> dict:
    run_id = audit.new_run_id()
    trace: list[dict] = []

    def log(kind: str, name: str, data: dict | None = None):
        trace.append(audit.log_step(run_id, target, len(trace), kind, name, data))

    log("start", "run", {"target": target, "info": info, "model": MODEL})
    tb = ToolBox(target, info)
    raw, mode = None, "fallback"

    if not force_fallback and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            raw = _agent_loop(tb, target, info, log)
            mode = "agent"
        except Exception as e:
            log("error", "agent_failed", {"error": f"{type(e).__name__}: {e}"[:300]})
    elif not force_fallback:
        log("error", "no_api_key", {})

    if raw is None:
        log("fallback", "deterministic_ranking", {"reason": "forced" if force_fallback else "agent unavailable"})
        raw = [{"ticker": r["ticker"], "type": r["type_tag"], "reason": None, "confidence": None}
               for r in tb.rank_by_correlation()]
        from proxy.guardrails import _auto_reason
        by = {r["ticker"]: r for r in tb.rank_by_correlation()}
        for p in raw:
            p["reason"] = _auto_reason(tb, by[p["ticker"]])

    picks, warnings = enforce(tb, raw, log, origin=mode)
    log("final", "top10", {"mode": mode, "warnings": warnings,
                           "picks": [{k: p[k] for k in ("rank", "ticker", "type", "confidence", "needs_pm_review", "origin")}
                                     for p in picks]})
    return {"run_id": run_id, "target": target, "mode": mode, "picks": picks,
            "warnings": warnings, "trace": trace}


def _agent_loop(tb: ToolBox, target: str, info: dict, log) -> list[dict]:
    import anthropic
    client = anthropic.Anthropic()
    msgs = [{"role": "user", "content":
             f"Target: {target} — {info.get('name')} | sector: {info['sector']} | industry: {info['industry']}\n"
             f"Description: {info.get('description')}\n"
             f"Price history available: {'no (private company)' if tb.private else str(len(tb.target_ret)) + ' monthly returns'}.\n"
             "Find and submit the top 10 proxies."}]
    for turn in range(MAX_TURNS):
        resp = client.messages.create(model=MODEL, max_tokens=4096, system=SYSTEM,
                                      tools=TOOL_SCHEMAS, messages=msgs)
        msgs.append({"role": "assistant", "content": resp.content})
        for b in resp.content:
            if b.type == "text" and b.text.strip():
                log("llm_text", f"turn {turn}", {"text": b.text[:500]})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            raise RuntimeError("model stopped without calling submit_ranking")
        results, submitted = [], None
        for u in uses:
            if u.name == "submit_ranking":
                submitted = u.input.get("picks", [])
                log("tool_call", u.name, {"input": {"n_picks": len(submitted)}})
                out = {"status": "received; guardrails will be applied"}
            else:
                log("tool_call", u.name, {"input": u.input})
                out = tb.call(u.name, u.input)
                log("tool_result", u.name, {"summary": _summ(out)})
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": _summ(out, 14000)})
        msgs.append({"role": "user", "content": results})
        if submitted is not None:
            return submitted
    raise RuntimeError("agent hit the turn limit without submitting")
