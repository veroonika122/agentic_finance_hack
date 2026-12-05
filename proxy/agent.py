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

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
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


def llm_configured() -> bool:
    """Direct API key, or Coder AI Bridge (ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN)."""
    return bool(os.environ.get("ANTHROPIC_API_KEY")
                or (os.environ.get("ANTHROPIC_BASE_URL") and os.environ.get("ANTHROPIC_AUTH_TOKEN")))


def make_client():
    import anthropic
    base, token = os.environ.get("ANTHROPIC_BASE_URL"), os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if base and token and not os.environ.get("ANTHROPIC_API_KEY"):
        return anthropic.Anthropic(base_url=base, auth_token=token)
    return anthropic.Anthropic()


def _stats_reason(p: dict) -> str:
    where = ("broad-market fallback, outside sector" if p["type"] == "broad_market"
             else "same industry" if p.get("same_industry") else "same sector")
    kind = p["type"].replace("_", " ")
    if p.get("correlation") is not None:
        return (f"{p['name']} ({kind}, {where}): correlation {p['correlation']:.2f}, tracking error "
                f"{p['tracking_error']:.0%} over {p['overlap_months']} months.")
    return f"{p['name']} ({kind}, {where}): ranked on business similarity only; no price overlap."


def _first_sentence(s: str, n: int = 170) -> str:
    s = " ".join((s or "").split())
    cut = s.find(". ")
    s = s[: cut + 1] if 0 < cut < n else s
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def enrich_reasons(tb: ToolBox, picks: list[dict], log) -> None:
    """Fallback/backfilled picks get a reason written from the stats plus a You.com snippet
    (sources = URLs actually returned). Any pick with an empty reason gets at least the stats text."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [p for p in picks if p["type"] != "blend" and (p["origin"] != "agent" or not p["reason"])]
    queries = {p["ticker"]: f"{p['name']} {p.get('industry') or ''} company business overview" for p in todo}
    if queries:
        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(tb.web_research, queries.values()))
        log("research", "reason_snippets", {"queries": len(queries), "purpose": "You.com snippets for fallback/backfilled reasons"})
    for p in picks:
        if p["origin"] != "agent" or not p["reason"]:
            hits = tb.research_hits.get(queries.get(p["ticker"], ""), [])
            base = _stats_reason(p)
            if hits and hits[0]["snippet"]:
                p["reason"] = f"{base} Web: {_first_sentence(hits[0]['snippet'])}"
                p["sources"] = [hits[0]["url"]] + list(p["sources"])
            else:
                p["reason"] = base


def run_agent(target: str, info: dict) -> dict:
    run_id = audit.new_run_id()
    trace: list[dict] = []

    def log(kind: str, name: str, data: dict | None = None):
        trace.append(audit.log_step(run_id, target, len(trace), kind, name, data))

    log("start", "run", {"target": target, "info": info, "model": MODEL})
    tb = ToolBox(target, info)
    raw, mode = None, "fallback"

    if llm_configured():
        try:
            raw = _agent_loop(tb, target, info, log)
            mode = "agent"
        except Exception as e:
            log("error", "agent_failed", {"error": f"{type(e).__name__}: {e}"[:300]})
    else:
        log("error", "no_api_key", {})

    if raw is None:
        log("fallback", "deterministic_ranking", {"reason": "agent unavailable"})
        raw = [{"ticker": r["ticker"], "type": r["type_tag"], "reason": None, "confidence": None}
               for r in tb.rank_by_correlation()]
        from proxy.guardrails import _auto_reason
        by = {r["ticker"]: r for r in tb.rank_by_correlation()}
        for p in raw:
            p["reason"] = _auto_reason(tb, by[p["ticker"]])

    picks, warnings = enforce(tb, raw, log, origin=mode)
    try:
        enrich_reasons(tb, picks, log)
    except Exception as e:  # reasons are cosmetic; never break a run
        log("error", "enrich_failed", {"error": f"{type(e).__name__}: {e}"[:200]})
    for p in picks:
        p["reason"] = p["reason"] or _stats_reason(p)
    log("final", "top10", {"mode": mode, "warnings": warnings,
                           "picks": [{k: p[k] for k in ("rank", "ticker", "type", "confidence", "needs_pm_review", "origin")}
                                     for p in picks]})
    return {"run_id": run_id, "target": target, "mode": mode, "picks": picks,
            "warnings": warnings, "trace": trace}


def _agent_loop(tb: ToolBox, target: str, info: dict, log) -> list[dict]:
    client = make_client()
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
