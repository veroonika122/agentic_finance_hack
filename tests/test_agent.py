"""Guardrail + agent-loop tests. Use the local price cache; the Anthropic client and the
MongoDB log are faked, so nothing here hits the network."""
from types import SimpleNamespace as NS

import pytest

from proxy import agent, audit
from proxy.guardrails import REQUIRED_TYPES, enforce
from proxy.tools import ToolBox, parse_blend
from proxy.universe import resolve_info


@pytest.fixture(autouse=True)
def no_mongo(monkeypatch):
    monkeypatch.setattr(audit, "log_step", lambda run_id, target, step, kind, name, data=None:
                        {"run_id": run_id, "step": step, "kind": kind, "name": name, "data": data or {}})


@pytest.fixture(scope="module")
def tb():
    try:
        box = ToolBox("ARM", resolve_info("ARM"))
        if len(box.pool()) < 10:
            pytest.skip("price cache not warm")
        return box
    except Exception:
        pytest.skip("universe/cache unavailable")


def run_enforce(tb, raw):
    logs = []
    picks, warnings = enforce(tb, raw, lambda k, n, d=None: logs.append((k, n, d)))
    return picks, warnings, logs


def test_out_of_sector_pick_dropped_and_single_broad_market(tb):
    raw = [{"ticker": t, "type": "peer", "reason": "x", "confidence": 0.9}
           for t in ["JPM", "SPY", "VOO", "AMD", "NVDA"]]
    picks, _, logs = run_enforce(tb, raw)
    tickers = [p["ticker"] for p in picks]
    assert "JPM" not in tickers                       # Financials: wrong sector
    assert sum(p["type"] == "broad_market" for p in picks) == 1
    assert any(k == "guardrail" and d["ticker"] == "JPM" for k, _, d in logs)


def test_blend_weight_clamped_to_80pct(tb):
    raw = [{"ticker": "BLEND:AMD+NVDA:0.95", "type": "blend", "reason": "x", "confidence": 0.9}]
    picks, _, _ = run_enforce(tb, raw)
    blend = next(p for p in picks if p["ticker"].startswith("BLEND:AMD+NVDA"))
    assert parse_blend(blend["ticker"])[2] == 0.8


def test_high_correlation_duplicate_dropped(tb):
    raw = [{"ticker": t, "type": "thematic_etf", "reason": "x", "confidence": 0.9} for t in ["SMH", "SOXX"]]
    picks, _, logs = run_enforce(tb, raw)
    assert not ({"SMH", "SOXX"} <= {p["ticker"] for p in picks})
    assert any(d and d.get("rule") == "correlation>0.95" for _, _, d in logs)


def test_top10_has_every_type_and_confidence(tb):
    picks, _, _ = run_enforce(tb, [{"ticker": "AMD", "type": "peer", "reason": "x", "confidence": 0.99}])
    assert len(picks) == 10
    assert set(REQUIRED_TYPES) <= {p["type"] for p in picks}
    assert all(0 <= p["confidence"] <= 1 for p in picks)
    assert all(p["needs_pm_review"] == (p["confidence"] < 0.6) for p in picks)


def test_private_target_is_low_confidence_and_flagged():
    box = ToolBox("ANTHROPIC", resolve_info("ANTHROPIC"))
    picks, warnings = enforce(box, [], lambda *a, **k: None)
    assert picks and all(p["confidence"] <= 0.35 and p["needs_pm_review"] for p in picks)
    assert warnings


def test_agent_confidence_cannot_exceed_evidence(tb):
    picks, _, _ = run_enforce(tb, [{"ticker": "XLK", "type": "sector_etf", "reason": "x", "confidence": 1.0}])
    xlk = next(p for p in picks if p["ticker"] == "XLK")
    assert xlk["confidence"] <= xlk["correlation"]


def test_agent_loop_runs_tools_then_submits(monkeypatch):
    """Scripted fake model: find_candidates -> get_stats -> submit_ranking."""
    def msg(*blocks):
        return NS(content=list(blocks))
    turns = iter([
        msg(NS(type="tool_use", id="1", name="find_candidates", input={})),
        msg(NS(type="tool_use", id="2", name="get_stats", input={"tickers": ["AMD", "SMH"]})),
        msg(NS(type="tool_use", id="3", name="submit_ranking", input={"picks": [
            {"ticker": "SMH", "type": "thematic_etf", "reason": "tracks semis", "confidence": 0.7}]})),
    ])
    fake = NS(messages=NS(create=lambda **kw: next(turns)))
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    res = agent.run_agent("ARM", resolve_info("ARM"))
    assert res["mode"] == "agent"
    calls = [s["name"] for s in res["trace"] if s["kind"] == "tool_call"]
    assert calls == ["find_candidates", "get_stats", "submit_ranking"]
    assert res["picks"][0]["ticker"] == "SMH" and len(res["picks"]) == 10


def test_agent_falls_back_when_api_fails(monkeypatch):
    import anthropic
    def boom():
        raise RuntimeError("no network")
    monkeypatch.setattr(anthropic, "Anthropic", boom)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    res = agent.run_agent("ARM", resolve_info("ARM"))
    assert res["mode"] == "fallback" and len(res["picks"]) == 10


def test_always_ten_with_diversity_and_peer_cap(tb):
    picks, _, _ = run_enforce(tb, [])
    assert len(picks) == 10
    types = {p["type"] for p in picks}
    assert {"peer", "sector_etf", "thematic_etf", "broad_market", "blend"} <= types
    peers = [p for p in picks if p["type"] == "peer"]
    assert len(peers) <= 4 and len({p["industry"] for p in peers}) >= min(3, len(peers))


@pytest.mark.parametrize("target", ["ARM", "ANTHROPIC", "NVDA"])
@pytest.mark.parametrize("raw_kind", ["empty", "all_peers"])
def test_every_holding_gets_index_fund_blend_and_stock(target, raw_kind):
    """Both the fallback (empty raw) and a model answer made only of stocks must end up with
    >=1 index fund (sector/broad ETF), >=1 blend and >=1 single stock among exactly 10 picks."""
    box = ToolBox(target, resolve_info(target))
    if len(box.pool()) < 10:
        pytest.skip("price cache not warm")
    raw = [] if raw_kind == "empty" else [
        {"ticker": r["ticker"], "type": "peer", "reason": "x", "confidence": 0.9}
        for r in box.rank_by_correlation() if r["type_tag"] == "peer"][:10]
    picks, _, _ = run_enforce(box, raw)
    types = [p["type"] for p in picks]
    assert len(picks) == 10
    assert "peer" in types, "no single stock"
    assert "blend" in types, "no blended proxy"
    assert any(t in ("sector_etf", "broad_market") for t in types), "no index fund"
