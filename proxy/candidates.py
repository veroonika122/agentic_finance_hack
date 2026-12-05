"""Filter the universe to same-sector candidates with full history and compute overlap stats."""
import numpy as np
import pandas as pd

from proxy.data import has_full_history, monthly_returns
from proxy.universe import get_universe, lookup

MIN_OVERLAP = 12  # months


def overlap_stats(target: pd.Series, cand: pd.Series) -> dict:
    """Correlation, annualised tracking error and beta over the overlapping months."""
    df = pd.concat([target, cand], axis=1, join="inner").dropna()
    n = len(df)
    if n < MIN_OVERLAP:
        return {"overlap_months": n, "correlation": np.nan, "tracking_error": np.nan, "beta": np.nan}
    t, c = df.iloc[:, 0], df.iloc[:, 1]
    return {
        "overlap_months": n,
        "correlation": float(t.corr(c)),
        "tracking_error": float((t - c).std(ddof=1) * np.sqrt(12)),
        "beta": float(np.cov(t, c, ddof=1)[0, 1] / c.var(ddof=1)),
    }


def get_candidates(ticker: str, target_info: dict | None = None, **kw) -> pd.DataFrame:
    """Same-sector (hard filter) universe members with >=10y history, excluding the target.
    Stats are computed over the overlap; for private/no-data targets they are NaN and
    `low_confidence` is True. Same-industry candidates rank first."""
    info = target_info or lookup(ticker)
    if info is None:
        raise ValueError(f"{ticker} is not in the universe; pass target_info with sector/industry")
    uni = get_universe()
    pool = uni[(uni.sector == info["sector"]) & (uni.ticker != ticker)]

    target_ret = monthly_returns(ticker, **kw)
    private = target_ret.empty
    rows = []
    for c in pool.to_dict("records"):
        if not has_full_history(c["ticker"], **kw):
            continue
        row = {**c, "same_industry": c["industry"] == info["industry"]}
        if private:
            row.update(overlap_months=0, correlation=np.nan, tracking_error=np.nan, beta=np.nan)
        else:
            row.update(overlap_stats(target_ret, monthly_returns(c["ticker"], **kw)))
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["low_confidence"] = private or df["correlation"].isna()
    return df.sort_values(["same_industry", "correlation"], ascending=[False, False],
                          na_position="last").reset_index(drop=True)
