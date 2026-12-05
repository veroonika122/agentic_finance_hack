"""Price download + parquet cache, monthly total returns, history start date."""
from pathlib import Path

import pandas as pd
import yfinance as yf

from proxy.universe import PRIVATE_COMPANIES

CACHE_DIR = Path("data/cache")
WINDOW_YEARS = 10


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.replace('/', '_')}.parquet"


def get_prices(ticker: str, refresh: bool = False, offline: bool = False) -> pd.Series:
    """Daily adjusted close (auto_adjust=True => dividends/splits included).
    Reads the cache first; empty Series if no data exists (e.g. private company)."""
    path = _cache_path(ticker)
    if path.exists() and not refresh:
        return pd.read_parquet(path)["close"]
    if offline or ticker.upper() in PRIVATE_COMPANIES:  # private: never hit Yahoo
        return pd.Series(dtype=float, name="close")
    try:
        df = yf.download(ticker, period="max", auto_adjust=True, progress=False)
    except Exception:
        df = pd.DataFrame()
    if df is None or df.empty:
        s = pd.Series(dtype=float, name="close")
    else:
        close = df["Close"]
        if isinstance(close, pd.DataFrame):  # multiindex columns in newer yfinance
            close = close.iloc[:, 0]
        s = close.dropna().rename("close")
        s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    if not s.empty:  # never cache failures, so a retry can succeed
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_parquet(path)
    return s


def monthly_returns(ticker: str, **kw) -> pd.Series:
    """Monthly total returns indexed by month-end. Current (incomplete) month dropped."""
    px = get_prices(ticker, **kw)
    if px.empty:
        return pd.Series(dtype=float, name=ticker)
    m = px.resample("ME").last()
    today = pd.Timestamp.today().normalize()
    if m.index[-1] > today:  # month not finished yet
        m = m.iloc[:-1]
    r = m.pct_change().dropna()
    r.name = ticker
    return r


def window_start(end: pd.Timestamp | None = None, years: int = WINDOW_YEARS) -> pd.Timestamp:
    """First month-end of the N-year window ending at the last complete month."""
    if end is None:
        end = (pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1))
    return (end - pd.DateOffset(years=years)) + pd.offsets.MonthEnd(0)


def history_start(ticker: str, **kw) -> pd.Timestamp | None:
    """First date with price data, or None if the ticker has no data."""
    px = get_prices(ticker, **kw)
    return None if px.empty else px.index[0]


def has_full_history(ticker: str, years: int = WINDOW_YEARS, **kw) -> bool:
    start = history_start(ticker, **kw)
    return start is not None and start <= window_start(years=years) - pd.offsets.MonthEnd(1)


def missing_history(tickers: list[str], years: int = WINDOW_YEARS, **kw) -> dict[str, dict]:
    """For each ticker: start date (or None) and whether it lacks full history."""
    out = {}
    for t in tickers:
        start = history_start(t, **kw)
        out[t] = {"start": start, "missing": not has_full_history(t, years, **kw), "no_data": start is None}
    return out


def window_index(years: int = WINDOW_YEARS) -> pd.DatetimeIndex:
    """Month-ends of the N-year backtest window (through the last complete month)."""
    end = pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)
    return pd.date_range(window_start(end, years), end, freq="ME")
