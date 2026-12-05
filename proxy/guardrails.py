"""Hard guardrails in plain Python, applied AFTER the LLM answers (or after the fallback ranker).
The model proposes; this module disposes. Nothing here can be talked out of a rule by a prompt.

1. Same sector only; exactly one broad-market ETF allowed, labeled as an out-of-sector fallback.
2. Blend leg weight never above 80% (clamped to [20%, 80%]).
3. Candidates correlated >0.95 with an already-chosen pick are dropped
   (a blend is exempt from comparison with its own two legs).
4. The top 10 includes at least one each of peer / sector_etf / thematic_etf / broad_market / blend
   (backfilled deterministically; if the universe can't supply one, it is reported as a gap).
5. Every pick gets a confidence score, capped by evidence; low confidence => "needs PM review".
"""
import pandas as pd

from proxy.candidates import MIN_OVERLAP
from proxy.data import has_full_history
from proxy.universe import get_universe
from proxy.tools import (MAX_BLEND_WEIGHT, MIN_BLEND_WEIGHT, ToolBox, blend_id, blend_name,
                         classify, parse_blend, proxy_returns)

REQUIRED_TYPES = ["peer", "sector_etf", "thematic_etf", "broad_market", "blend"]
TOP_N = 10
MAX_PEERS = 4
DUP_CORR = 0.95
LOW_CONFIDENCE = 0.60
NO_OVERLAP_CAP = 0.35  # business-similarity-only picks can never exceed this


def _legs(pid: str) -> set[str]:
    return set(parse_blend(pid)[:2]) if pid.startswith("BLEND:") else set()


def _pair_corr(a: str, b: str) -> float:
    df = pd.concat([proxy_returns(a), proxy_returns(b)], axis=1, join="inner").dropna()
    return float(df.iloc[:, 0].corr(df.iloc[:, 1])) if len(df) >= MIN_OVERLAP else 0.0


def _dup_of(pid: str, chosen: list[str]) -> tuple[str, float] | None:
    for c in chosen:
        if c in _legs(pid) or pid in _legs(c):
            continue
        corr = _pair_corr(pid, c)
        if corr > DUP_CORR:
            return c, corr
    return None


def _confidence(tb: ToolBox, pid: str, agent_conf) -> tuple[float, bool]:
    """Evidence-based confidence; the agent's self-reported value can only lower it."""
    s = tb.stats_for(pid)
    has_stats = s["overlap_months"] >= MIN_OVERLAP and s["correlation"] == s["correlation"]
    try:
        agent_conf = None if agent_conf is None else min(max(float(agent_conf), 0.0), 1.0)
    except (TypeError, ValueError):
        agent_conf = None
    if has_stats:
        ev = max(0.0, s["correlation"]) * min(1.0, s["overlap_months"] / 36)
        return round(ev if agent_conf is None else min(ev, agent_conf), 2), True
    return round(min(NO_OVERLAP_CAP, 0.3 if agent_conf is None else agent_conf), 2), False


def enforce(tb: ToolBox, raw: list[dict], log, origin: str = "agent") -> tuple[list[dict], list[str]]:
    """Validate and repair a ranked list. Returns (top-10 picks, warnings)."""
    pool, warnings = tb.pool(), []
    broad_target = tb.info["sector"] == "Broad Market"
    kept: list[dict] = []

    def accept(pid, tag, reason, agent_conf, sources, how, check_dup=True, meta=None, note=None):
        dup = _dup_of(pid, [k["ticker"] for k in kept]) if check_dup else None
        if dup:
            log("guardrail", "drop", {"ticker": pid, "rule": "correlation>0.95",
                                      "with": dup[0], "corr": round(dup[1], 3)})
            return False
        conf, has_stats = _confidence(tb, pid, agent_conf)
        s = tb.stats_for(pid)
        meta = meta or pool.get(pid, {})
        urls = [u for u in (sources or []) if u in tb.research_urls]
        src = urls + (["yfinance monthly total returns, %d-month overlap" % s["overlap_months"]] if has_stats
                      else ["universe description (business similarity only; no price overlap)"])
        kept.append({
            "ticker": pid, "name": blend_name(pid) if tag == "blend" else meta.get("name", pid), "type": tag,
            "industry": "blend" if tag == "blend" else meta.get("industry"),
            "same_industry": bool(meta.get("same_industry", False)),
            "reason": (reason or "").strip()[:300], "confidence": conf,
            "needs_pm_review": conf < LOW_CONFIDENCE or not has_stats,
            "correlation": None if not has_stats else round(s["correlation"], 3),
            "tracking_error": None if not has_stats else round(s["tracking_error"], 3),
            "beta": None if not has_stats else round(s["beta"], 3),
            "overlap_months": s["overlap_months"], "sources": src, "origin": how,
            "fallback_note": note or ("Broad-market fallback (outside target sector)" if tag == "broad_market" and not broad_target else None),
        })
        return True

    # ---- 1. validate the model's list --------------------------------------------
    broad_seen = False
    for p in raw:
        pid = str(p.get("ticker", "")).strip().upper().replace(" ", "")
        if pid.startswith("BLEND:"):
            try:
                a, b, w = parse_blend(pid)
            except Exception:
                log("guardrail", "drop", {"ticker": pid, "rule": "malformed blend id"})
                continue
            bad = [t for t in (a, b) if t not in pool or pool[t]["type_tag"] == "broad_market"]
            if bad or a == b:
                log("guardrail", "drop", {"ticker": pid, "rule": "blend legs must be distinct same-sector candidates", "bad": bad})
                continue
            w2 = min(max(w, MIN_BLEND_WEIGHT), MAX_BLEND_WEIGHT)
            if w2 != w:
                log("guardrail", "clamp", {"ticker": pid, "rule": "blend weight <=80%", "from": w, "to": w2})
            pid, tag = blend_id(a, b, w2), "blend"
        else:
            if pid not in pool:
                log("guardrail", "drop", {"ticker": pid, "rule": "not a same-sector (or broad-market fallback) candidate with >=10y history"})
                continue
            tag = pool[pid]["type_tag"]
            if tag != p.get("type"):
                log("guardrail", "retag", {"ticker": pid, "agent_type": p.get("type"), "type": tag})
            if tag == "broad_market" and not broad_target:
                if broad_seen:
                    log("guardrail", "drop", {"ticker": pid, "rule": "only one broad-market fallback allowed"})
                    continue
                broad_seen = True
        if any(k["ticker"] == pid for k in kept):
            continue
        accept(pid, tag, p.get("reason"), p.get("confidence"), p.get("sources"), origin)

    # ---- 2. backfill missing required types deterministically --------------------
    ranked = tb.rank_by_correlation()
    for t in REQUIRED_TYPES:
        if any(k["type"] == t for k in kept):
            continue
        done = False
        if t == "blend":
            f = tb.best_blend(ranked)
            if f and not any(k["ticker"] == f["blend_id"] for k in kept):
                done = accept(f["blend_id"], "blend",
                              f"Guardrail backfill: {f['name']} blend ({f['note']}), corr {f['correlation']} over {f['overlap_months']} months.", None, [], "guardrail_backfill")
        elif t == "broad_market" and broad_target:
            pass
        else:
            for r in ranked:
                if r["type_tag"] == t and not any(k["ticker"] == r["ticker"] for k in kept):
                    done = accept(r["ticker"], t, _auto_reason(tb, r), None, [], "guardrail_backfill")
                    if done:
                        break
        if done:
            log("guardrail", "backfill", {"type": t, "ticker": kept[-1]["ticker"]})
        else:
            msg = f"No {t} proxy could be supplied (universe has none usable for this sector)"
            warnings.append(msg)
            log("guardrail", "gap", {"type": t, "message": msg})

    # ---- 3. widen the candidate list so selection has real choice -----------------
    for r in ranked:
        if len(kept) >= TOP_N + 8:
            break
        if r["type_tag"] == "broad_market" and not broad_target:
            continue  # the single broad-market slot is already handled above
        if not any(k["ticker"] == r["ticker"] for k in kept):
            accept(r["ticker"], r["type_tag"], _auto_reason(tb, r), None, [], "guardrail_backfill")

    # ---- 4. select: one of each required type, <=4 peers spread over sub-industries --
    final = _select(kept)

    # ---- 5. never fewer than TOP_N: more blends, then relaxed duplicates, then out-of-sector ETFs
    def add_final(k):
        if k and k not in final and len(final) < TOP_N:
            final.append(k)

    def n_peers():
        return sum(1 for c in final if c["type"] == "peer")

    if len(final) < TOP_N:  # (a) blends of other top-pick pairs
        legs = [r["ticker"] for r in ranked if r["type_tag"] != "broad_market"][:6]
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                if len(final) >= TOP_N:
                    break
                f = tb.fit_blend(legs[i], legs[j])
                if "error" in f or any(k["ticker"] == f["blend_id"] for k in kept):
                    continue
                if accept(f["blend_id"], "blend", f"Blend of {f['name']} ({f['note']}).", None, [], "guardrail_backfill"):
                    add_final(kept[-1])
                    log("guardrail", "fill", {"type": "blend", "ticker": f["blend_id"]})
    if len(final) < TOP_N:  # (b) same-sector candidates that were only dropped as near-duplicates
        for r in ranked:
            if len(final) >= TOP_N:
                break
            if r["type_tag"] == "broad_market" and not broad_target:
                continue
            if r["type_tag"] == "peer" and n_peers() >= MAX_PEERS:
                continue
            if not any(k["ticker"] == r["ticker"] for k in final):
                kk = next((k for k in kept if k["ticker"] == r["ticker"]), None)
                if kk is None and accept(r["ticker"], r["type_tag"], _auto_reason(tb, r), None, [], "guardrail_backfill", check_dup=False):
                    kk = kept[-1]
                add_final(kk)
                log("guardrail", "fill", {"type": r["type_tag"], "ticker": r["ticker"], "note": "near-duplicate allowed to reach 10"})
        warnings.append("Same-sector pool is small: some picks are near-duplicates to reach 10 proposals.")
    if len(final) < TOP_N:  # (c) sector / thematic ETFs from other sectors, clearly labeled
        uni = get_universe()
        uni = uni[(uni["type"] != "stock") & (uni.sector != tb.info["sector"]) & (uni.sector != "Broad Market")]
        for r in uni.to_dict("records"):
            if len(final) >= TOP_N:
                break
            if r["ticker"] == tb.target or not has_full_history(r["ticker"]) or any(k["ticker"] == r["ticker"] for k in kept):
                continue
            meta = {"name": r["name"], "industry": r["industry"], "same_industry": False}
            if accept(r["ticker"], classify(r), _auto_reason_row(r), None, [], "guardrail_backfill", meta=meta,
                      note=f"Out-of-sector ETF ({r['sector']}), added because the same-sector pool is too small"):
                add_final(kept[-1])
                log("guardrail", "fill", {"type": classify(r), "ticker": r["ticker"], "note": "out-of-sector ETF"})
        warnings.append("Same-sector pool too small: out-of-sector ETFs were added (labeled) to reach 10 proposals.")
    final.sort(key=lambda k: kept.index(k))
    for i, k in enumerate(final, 1):
        k["rank"] = i
    if len(final) < TOP_N:
        warnings.append(f"Only {len(final)} proposals could be generated from the available universe.")
    if tb.private:
        warnings.append("Target has no price history: all picks rank on business similarity only (low confidence).")
    return final, warnings


def _select(kept: list[dict]) -> list[dict]:
    """Top-10 selection: one of each required type reserved, at most MAX_PEERS single-stock peers,
    peers from distinct sub-industries first."""
    chosen: list[dict] = []
    for t in REQUIRED_TYPES:
        k = next((k for k in kept if k["type"] == t), None)
        if k:
            chosen.append(k)

    def peers():
        return [c for c in chosen if c["type"] == "peer"]

    for k in kept:  # pass A: non-peers, and peers from sub-industries not used yet
        if len(chosen) >= TOP_N:
            break
        if k in chosen:
            continue
        if k["type"] == "peer" and (len(peers()) >= MAX_PEERS or k["industry"] in {p["industry"] for p in peers()}):
            continue
        chosen.append(k)
    for k in kept:  # pass B: peers repeating a sub-industry, up to the cap
        if len(chosen) >= TOP_N:
            break
        if k not in chosen and k["type"] == "peer" and len(peers()) < MAX_PEERS:
            chosen.append(k)
    return chosen


def _auto_reason(tb: ToolBox, r: dict) -> str:
    where = ("broad-market fallback, outside sector" if r["type_tag"] == "broad_market"
             else "same industry" if r["same_industry"] else "same sector")
    if r["overlap_months"] >= MIN_OVERLAP:
        return (f"{r['name']} ({r['type_tag'].replace('_', ' ')}, {where}): corr {r['correlation']:.2f}, "
                f"tracking error {r['tracking_error']:.0%} over {r['overlap_months']} months.")
    return f"{r['name']} ({r['type_tag'].replace('_', ' ')}, {where}): ranked on business similarity only; no price overlap."


def _auto_reason_row(r: dict) -> str:
    return f"{r['name']} ({classify(r).replace('_', ' ')}, outside the target's sector): added to complete the 10 proposals."
