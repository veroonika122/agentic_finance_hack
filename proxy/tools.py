"""Agent tools. Deterministic Python; the LLM only decides which to call and when.
A ToolBox is scoped to ONE target so the model cannot query anything else."""
import os

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from proxy import backtest as bt
from proxy.candidates import MIN_OVERLAP, overlap_stats
from proxy.data import has_full_history, monthly_returns, window_index
from proxy.universe import get_universe

load_dotenv(".env")

MAX_BLEND_WEIGHT = 0.8
MIN_BLEND_WEIGHT = 1 - MAX_BLEND_WEIGHT


def classify(row: dict) -> str:
    """peer | sector_etf | thematic_etf | broad_market"""
    if row["sector"] == "Broad Market":
        return "broad_market"
    if row["type"] == "stock":
        return "peer"
    return "sector_etf" if str(row["industry"]).endswith("Sector") else "thematic_etf"


def blend_id(a: str, b: str, w: float) -> str:
    return f"BLEND:{a}+{b}:{w:.2f}"


def parse_blend(pid: str) -> tuple[str, str, float]:
    _, pair, w = pid.split(":")
    a, b = pair.split("+")
    return a, b, float(w)


def parse_legs(pid: str) -> list[tuple[str, float]]:
    """Legs of a proxy id. Plain ticker -> [(t, 1.0)]. Agent blend `BLEND:A+B:w` or
    PM blend `BLEND:A@0.5+B@0.3+C@0.2` -> [(ticker, weight), ...]."""
    if not pid.startswith("BLEND:"):
        return [(pid, 1.0)]
    if pid.count(":") == 2:
        a, b, w = parse_blend(pid)
        return [(a, w), (b, 1 - w)]
    return [(t, float(w)) for t, w in (leg.split("@") for leg in pid.split(":", 1)[1].split("+"))]


def make_proxy_id(legs: list[tuple[str, float]]) -> str:
    """Single ticker for one leg, else a PM blend id. Weights are fractions summing to 1."""
    if len(legs) == 1:
        return legs[0][0]
    return "BLEND:" + "+".join(f"{t}@{w:.4f}" for t, w in legs)


def blend_name(pid: str) -> str:
    return " + ".join(f"{w:.0%} {t}" for t, w in parse_legs(pid))


def proxy_returns(pid: str) -> pd.Series:
    """Monthly returns of a single ticker or a blend proxy (monthly rebalanced)."""
    if pid.startswith("BLEND:"):
        legs = parse_legs(pid)
        df = pd.concat([monthly_returns(t) for t, _ in legs], axis=1, join="inner").dropna()
        out = sum(w * df.iloc[:, i] for i, (_, w) in enumerate(legs)) if len(df) else pd.Series(dtype=float)
    else:
        out = monthly_returns(pid)
    out.name = pid
    return out


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


class ToolBox:
    def __init__(self, target: str, info: dict):
        self.target, self.info = target, info
        self.target_ret = monthly_returns(target)
        self.private = self.target_ret.empty
        self.research_urls: set[str] = set()
        self.research_hits: dict[str, list[dict]] = {}
        self._pool: dict[str, dict] | None = None
        self._stats: dict[str, dict] = {}

    # ---- candidate pool (MongoDB universe) -------------------------------------
    def pool(self) -> dict[str, dict]:
        """Same-sector universe members with >=10y history (+ broad-market ETFs as the
        one labeled fallback when the target isn't itself broad-market)."""
        if self._pool is None:
            uni = get_universe()
            uni = uni[uni.ticker != self.target]
            keep = uni[uni.sector == self.info["sector"]]
            if self.info["sector"] != "Broad Market":
                keep = pd.concat([keep, uni[uni.sector == "Broad Market"]])
            pool = {}
            for r in keep.to_dict("records"):
                if has_full_history(r["ticker"]):
                    pool[r["ticker"]] = {
                        "ticker": r["ticker"], "name": r["name"], "type_tag": classify(r),
                        "industry": r["industry"], "description": r["description"],
                        "same_industry": r["industry"] == self.info["industry"],
                    }
            self._pool = pool
        return self._pool

    # ---- tools -----------------------------------------------------------------
    def find_candidates(self) -> dict:
        p = list(self.pool().values())
        return {"target": {k: self.info.get(k) for k in ("ticker", "name", "sector", "industry", "description")},
                "target_has_price_data": not self.private,
                "target_months_of_history": len(self.target_ret),
                "candidates": p, "count": len(p)}

    def stats_for(self, pid: str) -> dict:
        if pid not in self._stats:
            if self.private:
                s = {"overlap_months": 0, "correlation": np.nan, "tracking_error": np.nan, "beta": np.nan}
            else:
                s = overlap_stats(self.target_ret, proxy_returns(pid))
            self._stats[pid] = s
        return self._stats[pid]

    def get_stats(self, tickers: list[str]) -> dict:
        out = {}
        for t in tickers[:40]:
            if t not in self.pool():
                out[t] = {"error": "not in this target's candidate pool"}
                continue
            s = self.stats_for(t)
            out[t] = {k: _r(v) if k != "overlap_months" else v for k, v in s.items()}
        note = "target has no price history: no overlap, rank on business similarity only" if self.private else None
        return {"stats": out, "note": note}

    def fit_blend(self, a: str, b: str) -> dict:
        pool = self.pool()
        for t in (a, b):
            if t not in pool or pool[t]["type_tag"] == "broad_market":
                return {"error": f"{t} is not a same-sector candidate (broad-market ETFs cannot be blend legs)"}
        if a == b:
            return {"error": "blend legs must differ"}
        w, note = 0.5, "target has no price history: equal 50/50 weights, low confidence"
        df = pd.concat([self.target_ret, monthly_returns(a), monthly_returns(b)], axis=1, join="inner").dropna()
        if len(df) >= MIN_OVERLAP:
            t, ra, rb = (df.iloc[:, i] for i in range(3))
            d = ra - rb
            w_raw = float(np.cov(t - rb, d, ddof=1)[0, 1] / d.var(ddof=1))  # constrained OLS: w + (1-w) = 1
            w = float(np.clip(w_raw, MIN_BLEND_WEIGHT, MAX_BLEND_WEIGHT))
            note = f"regression weight {w_raw:.2f}" + (f" clamped to {w:.2f} (max {MAX_BLEND_WEIGHT:.0%})" if w != w_raw else "")
        pid = blend_id(a, b, w)
        s = self.stats_for(pid)
        return {"blend_id": pid, "name": blend_name(pid), "weight_a": round(w, 2), "weight_b": round(1 - w, 2),
                "correlation": _r(s["correlation"]), "tracking_error": _r(s["tracking_error"]),
                "overlap_months": s["overlap_months"], "note": note}

    def run_backtest(self, proxy: str) -> dict:
        if not (proxy in self.pool() or proxy.startswith("BLEND:")):
            return {"error": "proxy must be a pool ticker or a blend_id from fit_blend"}
        idx = window_index()
        spliced, mask = bt.splice_returns(self.target_ret, proxy_returns(proxy), idx)
        s = spliced.dropna()
        out = {"proxy": proxy, "window_months": len(idx), "months_proxied": int(mask.sum()),
               "months_own_data": int(len(idx) - mask.sum() - spliced.isna().sum()),
               "spliced_metrics": {k: _r(v) for k, v in bt.metrics(s).items()}}
        if len(self.target_ret) >= 24:  # holdout: how well does the proxy track the target's FIRST half?
            half = self.target_ret.iloc[: len(self.target_ret) // 2]
            h = overlap_stats(half, proxy_returns(proxy))
            out["holdout_first_half"] = {k: _r(v) for k, v in h.items()}
        return out

    def web_research(self, query: str) -> dict:
        """You.com search (GET /v1/search). Never raises: empty results on any failure."""
        key = os.environ.get("YDC_API_KEY")
        if not key:
            return {"results": [], "note": "web_research unavailable (no YDC_API_KEY)"}
        if query in self.research_hits:
            return {"results": self.research_hits[query]}
        try:
            r = requests.get("https://api.you.com/v1/search", params={"query": query},
                             headers={"X-API-Key": key}, timeout=8)
            r.raise_for_status()
            hits = (r.json().get("results") or {}).get("web") or []
            res = []
            for h in hits[:5]:
                snip = h.get("description") or " ".join(h.get("snippets") or [])
                if h.get("url"):
                    res.append({"title": h.get("title") or h["url"], "url": h["url"], "snippet": snip[:300]})
            self.research_urls.update(x["url"] for x in res)
            self.research_hits[query] = res
            return {"results": res}
        except Exception as e:
            return {"results": [], "note": f"web_research unavailable ({type(e).__name__})"}

    # ---- deterministic ranking (fallback + guardrail backfill) -----------------
    def rank_by_correlation(self) -> list[dict]:
        rows = []
        for t, c in self.pool().items():
            s = self.stats_for(t)
            rows.append({**c, **s})
        type_order = {"peer": 0, "thematic_etf": 1, "sector_etf": 2, "broad_market": 3}
        rows.sort(key=lambda r: (r["type_tag"] == "broad_market", not r["same_industry"],
                                 -(r["correlation"] if r["correlation"] == r["correlation"] else -9),
                                 type_order[r["type_tag"]]))
        return rows

    def best_blend(self, ranked: list[dict], exclude: set[str] = frozenset()) -> dict | None:
        legs = [r["ticker"] for r in ranked if r["type_tag"] != "broad_market" and r["ticker"] not in exclude][:6]
        best = None
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                f = self.fit_blend(legs[i], legs[j])
                if "error" in f:
                    continue
                key = f["tracking_error"] if f["tracking_error"] is not None else 0
                if best is None or key < best[0]:
                    best = (key, f)
        return best[1] if best else None

    # ---- dispatch --------------------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        try:
            if name == "find_candidates":
                return self.find_candidates()
            if name == "get_stats":
                return self.get_stats(list(args.get("tickers", [])))
            if name == "fit_blend":
                return self.fit_blend(args["ticker_a"], args["ticker_b"])
            if name == "web_research":
                return self.web_research(str(args.get("query", ""))[:300])
            if name == "run_backtest":
                return self.run_backtest(args["proxy"])
            return {"error": f"unknown tool {name}"}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}


TOOL_SCHEMAS = [
    {"name": "find_candidates",
     "description": "List same-sector candidate proxies from the MongoDB universe that have >=10y of history, each with type_tag (peer/sector_etf/thematic_etf/broad_market), industry, description. Also returns the target's profile. Call first.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_stats",
     "description": "Correlation, annualised tracking error and beta of each candidate vs the target over their overlapping months. Up to 40 tickers per call. Empty for private targets.",
     "input_schema": {"type": "object", "properties": {"tickers": {"type": "array", "items": {"type": "string"}}}, "required": ["tickers"]}},
    {"name": "fit_blend",
     "description": "Fit a 2-ticker blend by constrained regression (weights sum to 1, each capped at 80%). Returns a blend_id usable as a ticker in submit_ranking. Legs must be same-sector, not broad-market.",
     "input_schema": {"type": "object", "properties": {"ticker_a": {"type": "string"}, "ticker_b": {"type": "string"}}, "required": ["ticker_a", "ticker_b"]}},
    {"name": "web_research",
     "description": "You.com web search, useful for understanding a target's business (esp. private or newly listed companies) and finding comparable companies. May return empty results.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "run_backtest",
     "description": "Splice a proxy (ticker or blend_id) into the target's 10y window and return metrics (CAGR, vol, max drawdown, Sharpe), months proxied, and a holdout check on the target's first half of history when available.",
     "input_schema": {"type": "object", "properties": {"proxy": {"type": "string"}}, "required": ["proxy"]}},
    {"name": "submit_ranking",
     "description": "Final answer: ranked top-10 proxies (best first). Each pick needs type (peer|sector_etf|thematic_etf|broad_market|blend), a one-line reason, confidence 0-1, and sources (URLs from web_research only). Include at least one of each type. Guardrails will be enforced in code after submission.",
     "input_schema": {"type": "object", "properties": {"picks": {"type": "array", "items": {"type": "object", "properties": {
         "ticker": {"type": "string"}, "type": {"type": "string"}, "reason": {"type": "string"},
         "confidence": {"type": "number"}, "sources": {"type": "array", "items": {"type": "string"}}},
         "required": ["ticker", "type", "reason", "confidence"]}}}, "required": ["picks"]}},
]
