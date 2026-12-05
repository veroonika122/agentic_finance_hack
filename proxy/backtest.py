"""Splice proxy returns, portfolio returns (monthly rebalance), metrics."""
import numpy as np
import pandas as pd

PERIODS = 12


def splice_returns(target: pd.Series, proxy: pd.Series, index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """Over `index`, use the target's own returns where it has them and the proxy's
    returns elsewhere. Splices RETURNS, never prices. Returns (spliced, proxied_mask)."""
    own = target.reindex(index)
    filler = proxy.reindex(index)
    proxied = own.isna() & filler.notna()
    spliced = own.where(~own.isna(), filler)
    return spliced, proxied


def portfolio_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Monthly-rebalanced portfolio: each month's return is the weighted sum of
    holdings' returns with weights reset to target. Weights are normalised."""
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    return (returns[w.index] * w).sum(axis=1, min_count=len(w))


def naive_backtest(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Truncate to the period where every holding has data (the status quo)."""
    return portfolio_returns(returns.dropna(), weights)


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    if r.empty:
        return {"cagr": np.nan, "volatility": np.nan, "max_drawdown": np.nan, "sharpe": np.nan}
    wealth = (1 + r).cumprod()
    years = len(r) / PERIODS
    vol = r.std(ddof=1) * np.sqrt(PERIODS)
    return {
        "cagr": wealth.iloc[-1] ** (1 / years) - 1,
        "volatility": vol,
        "max_drawdown": max_drawdown(r),
        "sharpe": (r.mean() * PERIODS) / vol if vol > 0 else np.nan,  # rf = 0
    }


def max_drawdown(r: pd.Series) -> float:
    """Worst peak-to-trough decline of cumulative wealth (negative number)."""
    wealth = (1 + r.dropna()).cumprod()
    wealth = pd.concat([pd.Series([1.0]), wealth.reset_index(drop=True)], ignore_index=True)
    return float((wealth / wealth.cummax() - 1).min())


def assemble(raw: dict[str, pd.Series], proxies: dict[str, pd.Series],
             weights: dict[str, float], index: pd.DatetimeIndex) -> dict:
    """Build the naive (truncated) and proxied portfolios.
    raw: each holding's own monthly returns (empty Series if no data).
    proxies: chosen proxy returns for holdings that need one.
    Naive = holdings that have data, common period only, weights renormalised
    (holdings with no data at all, e.g. private companies, are dropped)."""
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    spliced, masks = {}, {}
    for t in w.index:
        own = raw.get(t, pd.Series(dtype=float))
        if t in proxies:
            spliced[t], masks[t] = splice_returns(own, proxies[t], index)
        else:
            spliced[t] = own.reindex(index)
            masks[t] = pd.Series(False, index=index)
    sp, mk = pd.DataFrame(spliced), pd.DataFrame(masks)
    proxied = portfolio_returns(sp, w.to_dict()).dropna()
    share = (mk.astype(float) * w).sum(axis=1).reindex(proxied.index)

    have = [t for t in w.index if not raw.get(t, pd.Series(dtype=float)).empty]
    dropped = [t for t in w.index if t not in have]
    own_df = pd.DataFrame({t: raw[t].reindex(index) for t in have}).dropna()
    naive = portfolio_returns(own_df, {t: w[t] for t in have}) if have and not own_df.empty \
        else pd.Series(dtype=float)
    return {"naive": naive, "proxied": proxied, "proxied_share": share, "dropped_from_naive": dropped}
