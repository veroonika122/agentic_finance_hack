"""Decision/audit log in MongoDB (collection proxy_decisions). Best-effort: never breaks a run."""
import json
import uuid
from datetime import datetime, timezone

import pandas as pd

COLLECTION = "proxy_decisions"


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def _clean(obj):
    return json.loads(json.dumps(obj, default=str))


def log_step(run_id: str, target: str, step: int, kind: str, name: str,
             data: dict | None = None) -> dict:
    """Append one step to the trace and write it to MongoDB. Returns the doc."""
    doc = {"run_id": run_id, "target": target, "step": step, "kind": kind, "name": name,
           "ts": datetime.now(timezone.utc), "data": _clean(data or {})}
    try:
        from proxy.db import get_db
        get_db()[COLLECTION].insert_one(dict(doc))
        doc["logged"] = True
    except Exception as e:  # offline / Mongo down: keep the in-memory trace
        doc["logged"] = False
        doc["log_error"] = str(e)[:120]
    return doc


def read_log(limit: int = 1000) -> pd.DataFrame:
    from proxy.db import get_db
    rows = list(get_db()[COLLECTION].find({}, {"_id": 0}).sort("ts", -1).limit(limit))
    return pd.DataFrame(rows)


def log_override(run_id: str, target: str, step: int, field: str, old, new, note: str = "") -> dict:
    """Record a PM change (active proxy, swapped ticker, blend weights) with old and new values."""
    return log_step(run_id or "manual", target, step, "pm_override", "PM override",
                    {"field": field, "old": old, "new": new, "note": note})
