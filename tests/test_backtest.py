import numpy as np
import pandas as pd
import pytest

from proxy.backtest import max_drawdown, metrics, portfolio_returns, splice_returns


def idx(n):
    return pd.date_range("2020-01-31", periods=n, freq="ME")


def test_splice_uses_proxy_only_before_inception():
    i = idx(6)
    target = pd.Series([0.10, 0.20, 0.30], index=i[3:])
    proxy = pd.Series([0.01, 0.02, 0.03, 0.99, 0.99, 0.99], index=i)
    out, mask = splice_returns(target, proxy, i)
    assert out.tolist() == [0.01, 0.02, 0.03, 0.10, 0.20, 0.30]
    assert mask.tolist() == [True, True, True, False, False, False]


def test_splice_is_on_returns_not_prices():
    i = idx(3)
    out, _ = splice_returns(pd.Series([0.5], index=i[2:]), pd.Series([0.1, 0.1, 0.1], index=i), i)
    assert np.prod(1 + out) == pytest.approx(1.1 * 1.1 * 1.5)


def test_splice_leaves_nan_when_proxy_also_missing():
    i = idx(3)
    out, mask = splice_returns(pd.Series([0.1], index=i[2:]), pd.Series([0.05], index=i[1:2]), i)
    assert np.isnan(out.iloc[0]) and not mask.iloc[0]


def test_max_drawdown_known_path():
    # wealth: 1.1, 0.55, 0.605 -> peak 1.1, trough 0.55 => -50%
    assert max_drawdown(pd.Series([0.10, -0.50, 0.10])) == pytest.approx(-0.5)


def test_max_drawdown_monotonic_up_is_zero():
    assert max_drawdown(pd.Series([0.01] * 5)) == 0


def test_max_drawdown_counts_initial_loss():
    assert max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(-0.2)


def test_portfolio_monthly_rebalance_and_normalised_weights():
    df = pd.DataFrame({"A": [0.10, 0.00], "B": [0.00, 0.10]}, index=idx(2))
    r = portfolio_returns(df, {"A": 2, "B": 2})
    assert r.tolist() == pytest.approx([0.05, 0.05])


def test_metrics_cagr_and_vol():
    r = pd.Series([0.01] * 12)
    m = metrics(r)
    assert m["cagr"] == pytest.approx(1.01**12 - 1)
    assert m["volatility"] == pytest.approx(0)
