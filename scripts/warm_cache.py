"""Download and cache every universe ticker plus the demo portfolio. Run before recording."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proxy.data import get_prices  # noqa: E402
from proxy.universe import get_universe  # noqa: E402

DEMO = ["SPY", "NVDA", "ARM", "ANTHROPIC"]  # ANTHROPIC is private: no data expected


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


if __name__ == "__main__":
    main()
