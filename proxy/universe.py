"""Candidate universe: data/universe.csv, mirrored into MongoDB."""
import pandas as pd

CSV_PATH = "data/universe.csv"
COLLECTION = "universe"


def load_csv(path: str = CSV_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def load_to_mongo(path: str = CSV_PATH) -> int:
    """Upsert every universe row into MongoDB (keyed by ticker). Returns row count."""
    from pymongo import UpdateOne
    from proxy.db import get_db

    df = load_csv(path)
    ops = [UpdateOne({"_id": r["ticker"]}, {"$set": r}, upsert=True) for r in df.to_dict("records")]
    get_db()[COLLECTION].bulk_write(ops)
    return len(ops)


def get_universe() -> pd.DataFrame:
    """Universe from MongoDB; falls back to the CSV so the demo works offline."""
    try:
        from proxy.db import get_db
        rows = list(get_db()[COLLECTION].find({}, {"_id": 0}))
        if rows:
            return pd.DataFrame(rows)
    except Exception:
        pass
    return load_csv()


PRIVATE_COMPANIES = {
    "ANTHROPIC": {
        "ticker": "ANTHROPIC", "name": "Anthropic (private)", "type": "private",
        "sector": "Technology", "industry": "Software - Infrastructure",
        "description": "Private frontier AI lab selling Claude models via API and subscriptions; no public price history",
    },
}


def resolve_info(ticker: str) -> dict | None:
    """Universe row, else a known private company, else None (caller asks the PM)."""
    return lookup(ticker) or PRIVATE_COMPANIES.get(ticker.upper())


def lookup(ticker: str) -> dict | None:
    df = get_universe()
    hit = df[df.ticker == ticker]
    return None if hit.empty else hit.iloc[0].to_dict()


if __name__ == "__main__":
    print(f"Loaded {load_to_mongo()} universe rows into MongoDB")
