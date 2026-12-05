"""PM-driven proxy editing: validate/evaluate a manual single-ticker or 2-3 leg blend, and
compare proxies against a holding's real returns. Pure functions; app.py only renders."""
import numpy as np
import pandas as pd

from proxy.candidates import overlap_stats
from proxy.data import monthly_returns
from proxy.tools import blend_name, make_proxy_id, parse_legs, proxy_returns
from proxy.universe import resolve_info

MAX_LEGS = 3
LEG_WARN = 0.80


def change_field(old: str, new: str) -> str:
    lo, ln = parse_legs(old), parse_legs(new)
    if len(lo) > 1 and [t for t, _ in lo] == [t for t, _ in ln]:
        return "blend_weights"
    return "proxy_ticker" if len(lo) == 1 and len(ln) == 1 else "active_proxy"


def evaluate(target: str, rows: list[tuple[str, float]], target_sector: str | None) -> dict:
    """rows: [(ticker, weight_percent)]. Returns id/name/stats plus errors (block) and warnings (don't)."""
    errors, warnings = [], []
    rows = [(str(t).strip().upper(), float(w or 0)) for t, w in rows if str(t or "").strip()]
    if not rows:
        return {"id": None, "errors": ["Enter at least one ticker."], "warnings": [], "stats": None}
    if len(rows) > MAX_LEGS:
        errors.append(f"A blend has at most {MAX_LEGS} tickers.")
    if len({t for t, _ in rows}) != len(rows):
        errors.append("Tickers must be distinct.")
    if len(rows) > 1:
        total = sum(w for _, w in rows)
        if abs(total - 100) > 0.05:
            errors.append(f"Weights sum to {total:.1f}%, must be 100%.")
        if any(w <= 0 for _, w in rows):
            errors.append("Every weight must be positive.")
    else:
        rows = [(rows[0][0], 100.0)]
    if errors:
        return {"id": None, "errors": errors, "warnings": [], "stats": None}
    legs = [(t, w / 100) for t, w in rows]
    for t, w in legs:
        info = resolve_info(t)
        if info is None:
            warnings.append(f"{t} is not in the universe: sector unknown.")
        elif target_sector and info["sector"] != target_sector:
            warnings.append(f"{t} is in {info['sector']}, not the target's sector ({target_sector}).")
        if len(legs) > 1 and w > LEG_WARN:
            warnings.append(f"{t} is {w:.0%} of the blend (above {LEG_WARN:.0%}).")
    pid = make_proxy_id(legs)
    ret = proxy_returns(pid)
    if ret.empty:
        return {"id": None, "errors": [f"No overlapping price history for {', '.join(t for t, _ in legs)}."],
                "warnings": warnings, "stats": None}
    tr = monthly_returns(target)
    stats = overlap_stats(tr, ret) if not tr.empty else {"overlap_months": 0, "correlation": np.nan,
                                                         "tracking_error": np.nan, "beta": np.nan}
    return {"id": pid, "name": blend_name(pid) if len(legs) > 1 else legs[0][0], "errors": [],
            "warnings": warnings, "stats": stats, "months": len(ret)}


def compare(target: str, pids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cumulative growth (start = 100) of the holding and each proxy over the common overlap,
    plus a stats table. Empty frames if the holding has no price history."""
    tr = monthly_returns(target)
    if tr.empty:
        return pd.DataFrame(), pd.DataFrame()
    series = {pid: proxy_returns(pid) for pid in pids}
    idx = tr.index
    for s in series.values():
        idx = idx.intersection(s.index)
    if len(idx) < 2:
        return pd.DataFrame(), pd.DataFrame()
    cols = {f"{target} (actual)": tr.loc[idx], **{(blend_name(p) if p.startswith("BLEND:") else p): series[p].loc[idx]
                                                  for p in pids}}
    cum = pd.DataFrame({k: (1 + v).cumprod() * 100 for k, v in cols.items()})
    cum = pd.concat([pd.DataFrame({c: [100.0] for c in cum}, index=[idx[0] - pd.offsets.MonthEnd(1)]), cum])
    rows = []
    for p in pids:
        s = overlap_stats(tr.loc[idx], series[p].loc[idx])
        rows.append({"Proxy": blend_name(p) if p.startswith("BLEND:") else p, "Correlation": s["correlation"],
                     "Tracking error": s["tracking_error"], "Beta": s["beta"],
                     "Total return": float((1 + series[p].loc[idx]).prod() - 1),
                     "Overlap (months)": s["overlap_months"]})
    rows.insert(0, {"Proxy": f"{target} (actual)", "Correlation": np.nan, "Tracking error": np.nan, "Beta": np.nan,
                    "Total return": float((1 + tr.loc[idx]).prod() - 1), "Overlap (months)": len(idx)})
    return cum, pd.DataFrame(rows)
