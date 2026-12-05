"""Download and cache every universe ticker plus the demo portfolio. Run before recording."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proxy.data import get_prices  # noqa: E402
from proxy.universe import get_universe  # noqa: E402

DEMO = ["SPY", "NVDA", "ARM", "ANTHROPIC"]  # ANTHROPIC is private: no data expected


def mirror_to_mongo(tickers: list[str]) -> int:
    """Upsert each ticker's monthly total returns into MongoDB proxypilot.prices (best-effort)."""
    from proxy.data import monthly_returns
    from proxy.db import get_db
    from pymongo import UpdateOne
    ops = []
    for t in tickers:
        r = monthly_returns(t, offline=True)
        if r.empty:
            continue
        ops.append(UpdateOne({"_id": t}, {"$set": {"ticker": t, "start": r.index[0].strftime("%Y-%m-%d"),
                                                   "months": len(r),
                                                   "monthly_returns": {d.strftime("%Y-%m-%d"): float(v) for d, v in r.items()}}},
                             upsert=True))
    if ops:
        get_db()["prices"].bulk_write(ops)
    return len(ops)


def main() -> None:
    tickers = list(dict.fromkeys(DEMO + get_universe().ticker.tolist()))
    ok, empty = 0, []
    for i, t in enumerate(tickers, 1):
        s = get_prices(t, refresh=True)
        if s.empty:
            empty.append(t)
        else:
            ok += 1
        print(f"[{i}/{len(tickers)}] {t}: {'no data' if s.empty else f'{len(s)} days from {s.index[0].date()}'}")
    print(f"\nCached {ok}; no data for {len(empty)}: {empty}")
    try:
        print(f"Mirrored {mirror_to_mongo(tickers)} tickers to MongoDB proxypilot.prices")
    except Exception as e:
        print(f"Mongo mirror skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    if "--mirror-only" in sys.argv:
        print(f"Mirrored {mirror_to_mongo(list(dict.fromkeys(DEMO + get_universe().ticker.tolist())))} tickers")
    else:
        main()
