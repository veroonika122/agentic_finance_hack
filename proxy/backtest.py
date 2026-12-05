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
