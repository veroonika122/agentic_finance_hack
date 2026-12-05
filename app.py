"""ProxyPilot — Streamlit UI only. All logic lives in proxy/."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv(".env")

from proxy import audit, backtest as bt  # noqa: E402
from proxy.agent import run_agent  # noqa: E402
from proxy.data import history_start, monthly_returns, window_index, window_start  # noqa: E402
from proxy.tools import proxy_returns  # noqa: E402
from proxy.universe import get_universe, resolve_info  # noqa: E402

HYPO = "Hypothetical — includes proxy data"
DEFAULT = pd.DataFrame({"Ticker": ["SPY", "NVDA", "ARM", "ANTHROPIC"], "Weight %": [40.0, 25.0, 20.0, 15.0]})

st.set_page_config(page_title="ProxyPilot", layout="wide")


@st.cache_data(show_spinner=False)
def own_returns(t: str) -> pd.Series:
    return monthly_returns(t)


@st.cache_data(show_spinner=False)
def hist_start(t: str):
    return history_start(t)


def fmt_pct(x):
    return "—" if x is None or pd.isna(x) else f"{x:.1%}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Portfolio")
    pf = st.data_editor(DEFAULT, num_rows="dynamic", use_container_width=True, hide_index=True)
    force_fb = st.toggle("Deterministic ranking only (no LLM)", value=False,
                         help="Skips the Claude agent; ranks by correlation. Guardrails still apply.")
    go_btn = st.button("Analyze portfolio", type="primary", use_container_width=True)

st.title("ProxyPilot")
st.caption("AI proxy picker for portfolio backtests — fills missing history with reviewed, guard-railed proxies.")
tab_main, tab_audit = st.tabs(["Portfolio", "Audit log"])

# ------------------------------------------------------------------ analysis
with tab_main:
    pf = pf.dropna(subset=["Ticker"])
    pf = pf[pf["Ticker"].astype(str).str.strip() != ""]
    tickers = [str(t).strip().upper() for t in pf["Ticker"]]
    weights = {t: float(w) for t, w in zip(tickers, pf["Weight %"].fillna(0)) if w and w > 0}

    infos, unresolved = {}, []
    for t in weights:
        i = resolve_info(t)
        (infos.__setitem__(t, i) if i else unresolved.append(t))
    if unresolved:
        st.warning("Not in the universe — tell us what these are so the agent can find same-sector proxies.")
        sectors = sorted(get_universe().sector.unique())
        for t in unresolved:
            c1, c2, c3 = st.columns([1, 1, 2])
            sec = c1.selectbox(f"{t} sector", sectors, key=f"sec_{t}")
            ind = c2.text_input(f"{t} industry", key=f"ind_{t}")
            desc = c3.text_input(f"{t} one-line description", key=f"desc_{t}")
            infos[t] = {"ticker": t, "name": t, "type": "unknown", "sector": sec,
                        "industry": ind or "Unknown", "description": desc or t}

    if go_btn:
        if not weights:
            st.error("Add at least one holding with a positive weight.")
            st.stop()
        runs = {}
        for t in weights:
            s = hist_start(t)
            if s is None or s > window_start() - pd.offsets.MonthEnd(1):
                with st.spinner(f"Agent researching proxies for {t}…"):
                    runs[t] = run_agent(t, infos[t], force_fallback=force_fb)
        for k in [k for k in st.session_state if k.startswith("choice_")]:
            del st.session_state[k]
        st.session_state.analysis = {"weights": weights, "infos": infos, "runs": runs}

    A = st.session_state.get("analysis")
    if not A:
        st.info("Enter a portfolio in the sidebar and click **Analyze portfolio**.")
        st.stop()

    W, runs = A["weights"], A["runs"]
    total = sum(W.values())

    # ---- missing-history panel
    st.subheader("1 · Missing history")
    ws = window_start()
    rows = []
    for t, w in W.items():
        s, r = hist_start(t), own_returns(t)
        status = ("No price data (private / unlisted)" if s is None else
                  f"Partial — starts {s.date()}" if t in runs else "Full 10y history")
        rows.append({"Ticker": t, "Weight": f"{w / total:.0%}", "History starts": "—" if s is None else str(s.date()),
                     "Months of returns": len(r), "Status": status})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Backtest window: {ws.date()} → today (10 years, monthly total returns).")

    # ---- proxy review per holding
    st.subheader("2 · Review proxies")
    if not runs:
        st.success("Every holding has a full 10-year history — nothing to proxy.")
    choices = {}
    for t, res in runs.items():
        picks = res["picks"]
        with st.container(border=True):
            st.markdown(f"**{t}** — {A['infos'][t].get('name', t)} · {W[t] / total:.0%} of portfolio · "
                        f"agent mode: `{res['mode']}`")
            if not picks:
                st.error("No eligible proxies found.")
                continue

            def label(p):
                flag = "  ⚠ needs PM review" if p["needs_pm_review"] else ""
                return f"#{p['rank']}  {p['name']} [{p['ticker'] if p['type'] != 'blend' else 'blend'}] · {p['type']} · conf {p['confidence']:.0%}{flag}"
            sel = st.selectbox("Proxy", range(len(picks)), format_func=lambda i: label(picks[i]),
                               key=f"choice_{t}", label_visibility="collapsed")
            p = picks[sel]
            choices[t] = p["ticker"]
            st.write(p["reason"])
            m = st.columns(5)
            m[0].metric("Confidence", f"{p['confidence']:.0%}")
            m[1].metric("Correlation", "n/a" if p["correlation"] is None else f"{p['correlation']:.2f}")
            m[2].metric("Tracking error", fmt_pct(p["tracking_error"]))
            m[3].metric("Beta", "n/a" if p["beta"] is None else f"{p['beta']:.2f}")
            m[4].metric("Overlap (months)", p["overlap_months"])
            if p["needs_pm_review"]:
                st.warning("Needs PM review — low confidence or no price overlap to validate against.")
            if p.get("fallback_note"):
                st.caption(f"🏷 {p['fallback_note']}")
            for w_ in res["warnings"]:
                st.caption(f"⚠ {w_}")
            st.caption("Sources: " + " · ".join(p["sources"]))
            with st.expander("Top 10 ranked proxies"):
                st.dataframe(pd.DataFrame([{
                    "Rank": q["rank"], "Proxy": q["name"], "Type": q["type"], "Confidence": q["confidence"],
                    "Review": "⚠ needs PM review" if q["needs_pm_review"] else "", "Origin": q["origin"],
                    "Reason": q["reason"]} for q in picks]), hide_index=True, use_container_width=True)
            with st.expander("Agent trace"):
                for s in res["trace"]:
                    d = s["data"]
                    if s["kind"] == "tool_call":
                        st.markdown(f"**→ tool call** `{s['name']}` `{json.dumps(d.get('input', {}))[:200]}`")
                    elif s["kind"] == "tool_result":
                        st.caption(f"← result: {d.get('summary', '')[:220]}")
                    elif s["kind"] == "guardrail":
                        st.markdown(f"🛡 **guardrail {s['name']}** `{json.dumps(d)[:200]}`")
                    elif s["kind"] in ("error", "fallback"):
                        st.markdown(f"⚠ **{s['kind']}** `{s['name']}` {json.dumps(d)[:200]}")
                    elif s["kind"] == "llm_text":
                        st.caption(f"💬 {d.get('text', '')[:300]}")
                    elif s["kind"] == "final":
                        st.markdown(f"✅ **final** mode `{d.get('mode')}`, {len(d.get('picks', []))} picks")
                st.caption(f"Run id `{res['run_id']}` — all steps logged to MongoDB `proxy_decisions`.")

    # ---- backtest
    st.subheader("3 · Naive vs proxied backtest")
    idx = window_index()
    raw = {t: own_returns(t) for t in W}
    proxies = {t: proxy_returns(c) for t, c in choices.items()}
    out = bt.assemble(raw, proxies, W, idx)
    naive, prox, share = out["naive"], out["proxied"], out["proxied_share"]

    def growth(r):
        g = (1 + r).cumprod() * 10_000
        start = pd.Series([10_000.0], index=[r.index[0] - pd.offsets.MonthEnd(1)])
        return pd.concat([start, g])

    fig = go.Figure()
    if len(prox):
        runs_ = (share.round(2) != share.round(2).shift()).cumsum()
        for _, seg in share.groupby(runs_):
            if seg.iloc[0] > 0:
                fig.add_vrect(x0=seg.index[0] - pd.offsets.MonthEnd(1), x1=seg.index[-1],
                              fillcolor="#f59e0b", opacity=0.10 + 0.30 * float(seg.iloc[0]), line_width=0, layer="below")
        g = growth(prox)
        fig.add_trace(go.Scatter(x=g.index, y=g, name=f"Proxied 10y ({HYPO})", line=dict(color="#2563eb", width=2.5)))
    if len(naive):
        g = growth(naive)
        fig.add_trace(go.Scatter(x=g.index, y=g, name="Naive (truncated)", line=dict(color="#64748b", width=2, dash="dot")))
    fig.add_annotation(xref="paper", yref="paper", x=0, y=1.12, showarrow=False, xanchor="left",
                       text=f"<b>{HYPO}</b> — shaded = proxied period (darker = more of the portfolio proxied)",
                       font=dict(color="#b45309", size=13))
    fig.update_layout(height=460, margin=dict(t=70, l=10, r=10, b=10), yaxis_title="Growth of $10,000",
                      legend=dict(orientation="h", y=-0.12), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    if out["dropped_from_naive"]:
        st.caption("Naive backtest drops holdings with no price data at all (" +
                   ", ".join(out["dropped_from_naive"]) + ") and renormalises weights.")

    mt = pd.DataFrame({"Naive (truncated)": bt.metrics(naive), f"Proxied ({HYPO})": bt.metrics(prox)}).T
    mt["Months"] = [len(naive), len(prox)]
    for c in ("cagr", "volatility", "max_drawdown"):
        mt[c] = mt[c].map(fmt_pct)
    mt["sharpe"] = mt["sharpe"].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")
    st.dataframe(mt.rename(columns={"cagr": "CAGR", "volatility": "Volatility", "max_drawdown": "Max drawdown",
                                    "sharpe": "Sharpe (rf=0)"}), use_container_width=True)

# ------------------------------------------------------------------ audit log
with tab_audit:
    st.subheader("Agent decision audit log")
    st.caption("Every tool call, guardrail action and final decision, read live from MongoDB `proxy_decisions`.")
    st.button("Refresh")
    try:
        log = audit.read_log(1000)
    except Exception as e:
        log = pd.DataFrame()
        st.error(f"Could not read MongoDB: {e}")
    if log.empty:
        st.info("No decisions logged yet — run an analysis.")
    else:
        log["data"] = log["data"].map(lambda d: json.dumps(d, default=str)[:400])
        runs_tbl = (log.groupby("run_id").agg(target=("target", "first"), started=("ts", "min"), steps=("step", "count"))
                    .sort_values("started", ascending=False).reset_index())
        st.dataframe(runs_tbl, hide_index=True, use_container_width=True)
        rid = st.selectbox("Inspect run", runs_tbl["run_id"])
        kinds = st.multiselect("Step kinds", sorted(log["kind"].unique()), default=sorted(log["kind"].unique()))
        sel = log[(log["run_id"] == rid) & log["kind"].isin(kinds)].sort_values("step")
        st.dataframe(sel[["step", "kind", "name", "data", "ts"]], hide_index=True, use_container_width=True)
