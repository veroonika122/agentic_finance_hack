import pytest

from proxy import manual
from proxy.data import CACHE_DIR

pytestmark = pytest.mark.skipif(not (CACHE_DIR / "NVDA.parquet").exists(), reason="price cache is cold")


def test_blend_weights_must_sum_to_100():
    r = manual.evaluate("ARM", [("AMD", 50), ("NVDA", 40)], "Technology")
    assert r["id"] is None and r["errors"]


def test_blend_warns_but_does_not_block():
    r = manual.evaluate("ARM", [("AMD", 90), ("XLE", 10)], "Technology")
    assert r["id"] and not r["errors"]
    assert any("above 80%" in w for w in r["warnings"]) and any("Energy" in w for w in r["warnings"])


def test_three_leg_blend_has_stats():
    r = manual.evaluate("ARM", [("AMD", 50), ("NVDA", 30), ("AAPL", 20)], "Technology")
    assert r["stats"]["overlap_months"] > 12 and -1 <= r["stats"]["correlation"] <= 1


def test_four_legs_rejected():
    r = manual.evaluate("ARM", [("AMD", 25), ("NVDA", 25), ("AAPL", 25), ("MSFT", 25)], "Technology")
    assert r["id"] is None


def test_compare_overlay():
    cum, stats = manual.compare("NVDA", ["AMD", "BLEND:AMD@0.5000+SMH@0.5000"])
    assert cum.shape[1] == 3 and len(stats) == 3
