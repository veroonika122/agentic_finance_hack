"""ProxyPilot AI — Streamlit UI only. All logic lives in proxy/."""
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv(".env")

from proxy import audit, backtest as bt, manual  # noqa: E402
from proxy.agent import run_agent  # noqa: E402
from proxy.data import history_start, monthly_returns, window_index, window_start  # noqa: E402
from proxy.tools import blend_name, parse_legs, proxy_returns  # noqa: E402
from proxy.universe import PRIVATE_COMPANIES, get_universe  # noqa: E402

HYPO = "Hypothetical — includes proxy data"
DEFAULT_W = {"SPY": 40.0, "NVDA": 25.0, "ARM": 20.0, "ANTHROPIC": 15.0}

st.set_page_config(page_title="ProxyPilot AI", layout="wide")
ss = st.session_state


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def hover_style() -> dict:
    dark = is_dark()
    return dict(bgcolor="#2A2420" if dark else "#FFFFFF", bordercolor="#E8590C",
                font=dict(color="#F4EDE6" if dark else "#1F2937", size=13))


NAIVE_COLOR_DARK, NAIVE_COLOR_LIGHT = "#E5E7EB", "#374151"


def plotly_template() -> str:
    """Match Plotly to the active Streamlit theme; neutral template if the theme is unavailable."""
    try:
        return "plotly_dark" if st.context.theme.type == "dark" else "plotly_white"
    except Exception:
        return "simple_white"


# ------------------------------------------------------------------ helpers
@st.cache_data(show_spinner=False, ttl=600)
def universe_rows() -> dict:
    return {r["ticker"]: r for r in get_universe().to_dict("records")}


@st.cache_data(show_spinner=False)
def own_returns(t: str) -> pd.Series:
    return monthly_returns(t)


@st.cache_data(show_spinner=False)
def hist_start(t: str):
    return history_start(t)


def txt(x, default: str = "") -> str:
    """Clean display string: None / NaN / 'None' / 'nan' become `default`."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return default
    s = str(x).strip()
    return default if s.lower() in ("none", "nan", "") else s


def pct(x, d: int = 1):
    return "—" if x is None or pd.isna(x) else f"{x:.{d}%}"


def num(x):
    return "—" if x is None or pd.isna(x) else f"{x:.2f}"


def info_for(t: str) -> dict | None:
    return ss.custom.get(t) or universe_rows().get(t) or PRIVATE_COMPANIES.get(t)


def label(t: str) -> str:
    i = info_for(t)
    return f"{t} — {txt(i.get('name'), t)}" if i else t


def pname(pid: str, picks: list[dict]) -> str:
    if pid.startswith("BLEND:"):
        return blend_name(pid)
    hit = next((p for p in picks if p["ticker"] == pid), None)
    return txt(hit and hit["name"], pid)


# ------------------------------------------------------------------ state
if "custom" not in ss:
    ss.custom = dict(PRIVATE_COMPANIES)
    ss.sel = list(DEFAULT_W)
    ss.weights = dict(DEFAULT_W)
    ss.wver = 0
    ss.active, ss.ver, ss.last_sel, ss.step = {}, {}, {}, {}


SECTOR_MAP = {"Financial Services": "Financials", "Consumer Cyclical": "Consumer Discretionary",
              "Consumer Defensive": "Consumer Staples", "Basic Materials": "Materials"}


def register(t: str) -> None:
    """Make an unknown typed ticker usable: look up sector/industry (best effort), else assume Technology."""
    if info_for(t):
        return
    sector, industry, name = "Technology", "Unknown", t
    try:
        import yfinance as yf
        i = yf.Ticker(t).info or {}
        sector = SECTOR_MAP.get(i.get("sector"), i.get("sector")) or sector
        industry, name = i.get("industry") or industry, i.get("shortName") or t
    except Exception:
        pass
    if sector not in {r["sector"] for r in universe_rows().values()}:
        sector = "Technology"
    ss.custom[t] = {"ticker": t, "name": name, "type": "unknown", "sector": sector, "industry": industry,
                    "description": f"{name} ({industry})"}


def on_select_change():
    """Typed tickers are accepted on Enter: normalize case, register unknowns, drop duplicates."""
    seen = []
    for x in ss.sel:
        t = str(x).strip().upper()
        if t and t not in seen:
            register(t)
            seen.append(t)
    ss.sel = seen


def add_ticker():
    t = txt(ss.get("new_t")).upper()
    if not t:
        return
    if not info_for(t):
        ss.custom[t] = {"ticker": t, "name": txt(ss.get("new_name"), t), "type": "unknown",
                        "sector": ss.get("new_sector"), "industry": txt(ss.get("new_ind"), "Unknown"),
                        "description": txt(ss.get("new_desc"), t)}
    if t not in ss.sel:
        ss.sel = ss.sel + [t]
    ss.new_t = ""


def equal_weights():
    ss.weights = {t: round(100 / len(ss.sel), 2) for t in ss.sel}
    ss.wver += 1


def normalize_weights():
    tot = sum(ss.weights.get(t, 0) for t in ss.sel) or 1
    ss.weights = {t: round(ss.weights.get(t, 0) * 100 / tot, 2) for t in ss.sel}
    ss.wver += 1


def set_active(t: str, run_id: str, new: str, note: str = ""):
    old = ss.active.get(t)
    if old == new:
        return
    ss.active[t] = new
    ss.step[t] = ss.step.get(t, 100) + 1
    audit.log_override(run_id, t, ss.step[t], manual.change_field(old, new) if old else "active_proxy", old, new, note)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1 · Build portfolio")
    st.caption("Search a holding, then set how much of the portfolio each one is.")
    options = sorted(set(universe_rows()) | set(ss.custom))
    st.multiselect("Holdings (search by ticker or name)", options, format_func=label, key="sel", accept_new_options=True, on_change=on_select_change,
                   help="Type to search, then press Enter or click to add. Any other ticker you type is added too.")
    with st.expander("Add a ticker not in the list"):
        st.text_input("Ticker (e.g. ANTHROPIC), press Enter to add", key="new_t", on_change=add_ticker)
        nt = txt(ss.get("new_t")).upper()
        if nt and not info_for(nt):
            st.caption("Unknown ticker: tell the agent what it is so it can find same-sector proxies.")
            st.text_input("Name", key="new_name")
            st.selectbox("Sector", sorted({r["sector"] for r in universe_rows().values()}), key="new_sector")
            st.text_input("Industry", key="new_ind")
            st.text_input("One-line description", key="new_desc")
        st.button("Add to portfolio", on_click=add_ticker, disabled=not nt)

    sel = list(ss.sel)
    if sel != ss.get("prev_sel", sel):  # ticker added/removed: rebalance silently so the sum stays 100%
        keep = {t: ss.weights.get(t, 0.0) for t in sel if t in ss.get("prev_sel", [])}
        new = [t for t in sel if t not in keep]
        share = 100.0 / len(sel)
        scale = (100.0 - share * len(new)) / (sum(keep.values()) or 1.0) if keep else 0.0
        ss.weights = {t: round(keep[t] * scale if t in keep else share, 2) for t in sel}
        if keep:
            drift = round(100.0 - sum(ss.weights.values()), 2)
            ss.weights[sel[-1] if sel[-1] in keep else next(iter(keep))] += drift
        ss.wver += 1
    ss.prev_sel = list(sel)
    wdf = pd.DataFrame({"Ticker": sel, "Weight %": [float(ss.weights.get(t, 0.0)) for t in sel]})
    ed = st.data_editor(wdf, key=f"wt_{ss.wver}_{'|'.join(sel)}", hide_index=True, disabled=["Ticker"],
                        width="stretch",
                        column_config={"Weight %": st.column_config.NumberColumn(min_value=0.0, max_value=100.0,
                                                                                 step=1.0, format="%.1f")})
    for t, w in zip(ed["Ticker"], ed["Weight %"]):
        ss.weights[t] = 0.0 if pd.isna(w) else float(w)
    total = float(ed["Weight %"].fillna(0).sum())
    ok = bool(sel) and abs(total - 100) < 0.05
    if ok:
        st.caption(f"Total weight: {total:.1f}%")
    elif sel:
        st.info(f"Weights add up to {total:.1f}%. Use “Normalize to 100%” or adjust them to reach 100% before analyzing.")
    b1, b2 = st.columns(2)
    b1.button("Equal weight", on_click=equal_weights, disabled=not sel, width="stretch")
    b2.button("Normalize to 100%", on_click=normalize_weights, disabled=not sel or total <= 0, width="stretch")
    go_btn = st.button("Analyze portfolio", type="primary", width="stretch", disabled=not ok,
                       help="Finds holdings with less than 10 years of history and proposes proxies for them.")

st.title("ProxyPilot AI")
st.caption("Backtest a full 10 years even when some holdings are new or private: the AI proposes similar stand-ins (proxies), you decide.")
st.markdown("**1 · Build portfolio** (sidebar)  →  **2 · Review proxies**  →  **3 · Results**")
tab_main, tab_audit = st.tabs(["Portfolio", "Audit log"])

# ------------------------------------------------------------------ analysis
with tab_main:
    if go_btn:
        weights = {t: ss.weights[t] for t in sel if ss.weights.get(t, 0) > 0}
        infos = {t: info_for(t) for t in weights}
        need = [t for t in weights if hist_start(t) is None or hist_start(t) > window_start() - pd.offsets.MonthEnd(1)]
        with st.spinner(f"Agent researching proxies for {', '.join(need) or 'nothing'}…"):
            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(lambda t: run_agent(t, infos[t]), need))
        runs = dict(zip(need, results))
        ss.active, ss.ver, ss.last_sel, ss.step = {}, {}, {}, {}
        for t, r in runs.items():
            if r["picks"]:
                ss.active[t] = r["picks"][0]["ticker"]
        ss.analysis = {"weights": weights, "infos": infos, "runs": runs}

    A = ss.get("analysis")
    if not A:
        st.info("Step 1: pick your holdings in the sidebar and set weights to 100%. Then click **Analyze portfolio**.")
        st.stop()

    W, runs = A["weights"], A["runs"]
    total_w = sum(W.values())

    # ---- 1. missing history
    st.subheader("2 · Review proxies")
    st.markdown("**Which holdings are missing history?**")
    rows = []
    for t, w in W.items():
        s, r = hist_start(t), own_returns(t)
        status = ("No price data (private / unlisted)" if s is None else
                  f"Partial — starts {s.date()}" if t in runs else "Full 10y history")
        rows.append({"Ticker": t, "Weight": f"{w / total_w:.0%}", "History starts": "—" if s is None else str(s.date()),
                     "Months of returns": len(r), "Status": status})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Backtest window: {window_start().date()} → today (10 years, monthly total returns).")

    # ---- 2. review proxies
    st.markdown("**Choose a stand-in for each one**")
    if not runs:
        st.success("Every holding has a full 10-year history — nothing to proxy.")
    for t, res in runs.items():
        picks = res["picks"]
        with st.container(border=True):
            st.markdown(f"**{t}** — {txt(A['infos'][t].get('name'), t)} · {W[t] / total_w:.0%} of portfolio · "
                        f"agent mode: `{res['mode']}`")
            if not picks:
                st.error("No eligible proxies found.")
                continue
            ss.ver.setdefault(t, 0)
            act = ss.active[t]
            tbl = pd.DataFrame([{
                "": "★ Recommended" if i == 0 else "", "Rank": q["rank"], "Proxy": txt(q["name"], q["ticker"]),
                "Type": txt(q["type"]).replace("_", " "), "Confidence": q["confidence"],
                "Corr": q["correlation"], "Track. err.": q["tracking_error"],
                "Reason": txt(q["reason"])} for i, q in enumerate(picks)])
            st.caption("10 proposed proxies, best first. Click a row to use it; the results below update at once.")
            styled = tbl.style.apply(lambda r: ["background-color: rgba(232,89,12,0.22); font-weight: 600"
                                                if r.name == 0 else "" for _ in r], axis=1)
            ev = st.dataframe(styled, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                              key=f"tbl_{t}_{ss.ver[t]}",
                              column_config={"Confidence": st.column_config.NumberColumn(format="percent"),
                                             "Corr": st.column_config.NumberColumn(format="%.2f"),
                                             "Track. err.": st.column_config.NumberColumn(format="percent")})
            sel_rows = ev.selection.rows
            if sel_rows and sel_rows[0] != ss.last_sel.get(t):
                ss.last_sel[t] = sel_rows[0]
                set_active(t, res["run_id"], picks[sel_rows[0]]["ticker"], "selected from proposed table")
                st.rerun()

            cur = next((q for q in picks if q["ticker"] == act), None)
            st.markdown(f"**Active proxy:** {pname(act, picks)}" + ("  ·  ★ Recommended" if act == picks[0]["ticker"] else ""))
            if cur:
                if txt(cur["reason"]):
                    st.write(cur["reason"])
                m = st.columns(5)
                m[0].metric("Confidence", pct(cur["confidence"], 0), help="How much evidence supports this proxy. Low = please review.")
                m[1].metric("Correlation", num(cur["correlation"]), help="1.0 = moves exactly with the holding; 0 = unrelated.")
                m[2].metric("Tracking error", pct(cur["tracking_error"]), help="How far the proxy's returns stray from the real holding's (lower is better).")
                m[3].metric("Beta", num(cur["beta"]), help="1.5 = tends to move 50% more than the proxy.")
                m[4].metric("Overlap (months)", cur["overlap_months"])
                if cur["needs_pm_review"]:
                    st.warning("Needs PM review — low confidence or no price overlap to validate against.")
                if txt(cur.get("fallback_note")):
                    st.caption(f"🏷 {cur['fallback_note']}")
                srcs = [s for s in (cur.get("sources") or []) if txt(s)]
                if srcs:
                    st.caption("Sources: " + " · ".join(srcs))
            for w_ in res["warnings"]:
                st.caption(f"⚠ {w_}")

            with st.expander("Edit proxy / build a blend (1–3 tickers)"):
                legs = parse_legs(act)
                ldf = pd.DataFrame({"Ticker": [a for a, _ in legs], "Weight %": [round(b * 100, 2) for _, b in legs]})
                led = st.data_editor(ldf, num_rows="dynamic", hide_index=True, width="stretch",
                                     key=f"legs_{t}_{ss.ver[t]}_{act}",
                                     column_config={"Weight %": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.1f")})
                ev_ = manual.evaluate(t, list(zip(led["Ticker"].fillna(""), led["Weight %"].fillna(0))),
                                      A["infos"][t].get("sector"))
                for e in ev_["errors"]:
                    st.error(e)
                for w_ in ev_["warnings"]:
                    st.warning(w_)
                if ev_["stats"] is not None:
                    s_ = ev_["stats"]
                    c = st.columns(4)
                    c[0].metric("Correlation", num(s_["correlation"]))
                    c[1].metric("Tracking error", pct(s_["tracking_error"]))
                    c[2].metric("Beta", num(s_["beta"]))
                    c[3].metric("Overlap (months)", s_["overlap_months"])
                    if s_["overlap_months"] == 0:
                        st.caption("Target has no price history: no statistics to validate against.")
                if st.button("Set as active proxy", key=f"apply_{t}", disabled=ev_["id"] is None or ev_["id"] == act):
                    set_active(t, res["run_id"], ev_["id"], "PM edited proxy / blend")
                    ss.ver[t] += 1
                    ss.last_sel[t] = None
                    st.rerun()

    # ---- 3. backtest
    st.subheader("3 · Results")
    idx = window_index()
    raw = {t: own_returns(t) for t in W}
    proxies = {t: proxy_returns(ss.active[t]) for t in runs if t in ss.active}
    out = bt.assemble(raw, proxies, W, idx)
    naive, prox, share = out["naive"], out["proxied"], out["proxied_share"]

    def growth(r):
        g = (1 + r).cumprod() * 10_000
        start = pd.Series([10_000.0], index=[r.index[0] - pd.offsets.MonthEnd(1)])
        return pd.concat([start, g])

    pm = bt.metrics(prox)
    k = st.columns(4)
    k[0].metric("CAGR (10y, proxied)", pct(pm["cagr"]), help="Compound annual growth rate of the full 10-year backtest.")
    k[1].metric("Volatility", pct(pm["volatility"]), help="Annualised standard deviation of monthly returns.")
    k[2].metric("Max drawdown", pct(pm["max_drawdown"]), help="Worst peak-to-trough fall.")
    k[3].metric("History proxied", pct(float(share.mean()) if len(share) else float("nan"), 0),
                help="Average share of the portfolio, over the 10 years, that is filled with proxy returns.")
    st.warning(f"**{HYPO}** — shaded areas of the chart are periods filled with proxy returns, not real history.")
    fig = go.Figure()
    if len(prox):
        runs_ = (share.round(2) != share.round(2).shift()).cumsum()
        for _, seg in share.groupby(runs_):
            if seg.iloc[0] > 0:
                fig.add_vrect(x0=seg.index[0] - pd.offsets.MonthEnd(1), x1=seg.index[-1],
                              fillcolor="#f59e0b", opacity=0.10 + 0.30 * float(seg.iloc[0]), line_width=0, layer="below")
        g = growth(prox)
        fig.add_trace(go.Scatter(x=g.index, y=g, name=f"Proxied 10y ({HYPO})", line=dict(color="#E8590C", width=2.5)))
    if len(naive):
        g = growth(naive)
        fig.add_trace(go.Scatter(x=g.index, y=g, name="Naive (truncated)", line=dict(color=NAIVE_COLOR_DARK if is_dark() else NAIVE_COLOR_LIGHT, width=2.5, dash="dot")))
    fig.add_annotation(xref="paper", yref="paper", x=0, y=1.22, showarrow=False, xanchor="left",
                       text=f"<b>{HYPO}</b> — shaded = proxied period (darker = more of the portfolio proxied)",
                       font=dict(color="#b45309", size=13))
    fig.update_xaxes(rangeselector=dict(buttons=[
        dict(count=1, label="1M", step="month", stepmode="backward"),
        dict(count=6, label="6M", step="month", stepmode="backward"),
        dict(count=1, label="YTD", step="year", stepmode="todate"),
        dict(count=1, label="1Y", step="year", stepmode="backward"),
        dict(count=5, label="5Y", step="year", stepmode="backward"),
        dict(count=10, label="10Y", step="year", stepmode="backward"),
        dict(label="Max", step="all")], y=1.02))
    fig.update_layout(template=plotly_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=500, margin=dict(t=100, l=10, r=10, b=10), yaxis_title="Growth of $10,000",
                      legend=dict(orientation="h", y=-0.12), hovermode="x unified", hoverlabel=hover_style())
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1,
                     spikecolor="#E8590C", spikedash="dot")
    st.plotly_chart(fig, width="stretch", theme=None)
    if out["dropped_from_naive"]:
        st.caption("Truncated (naive) backtest drops holdings with no price data at all (" +
                   ", ".join(out["dropped_from_naive"]) + ") and renormalises weights.")

    mt = pd.DataFrame({"Naive (truncated)": bt.metrics(naive), f"Proxied ({HYPO})": bt.metrics(prox)}).T
    mt["Months"] = [len(naive), len(prox)]
    for c in ("cagr", "volatility", "max_drawdown"):
        mt[c] = mt[c].map(pct)
    mt["sharpe"] = mt["sharpe"].map(num)
    st.dataframe(mt.rename(columns={"cagr": "CAGR", "volatility": "Volatility", "max_drawdown": "Max drawdown",
                                    "sharpe": "Sharpe (rf=0)"}), width="stretch")

    # ---- 4. comparison tool
    st.markdown("**Optional: compare proxies against a real holding**")
    cands = [t for t in W if not own_returns(t).empty]
    if not cands:
        st.caption("No holding with price history to compare against.")
    else:
        c1, c2 = st.columns([1, 3])
        ct = c1.selectbox("Holding", cands, key="cmp_t")
        pool = [q["ticker"] for q in runs[ct]["picks"]] if ct in runs else []
        if ct in ss.active and ss.active[ct] not in pool:
            pool.append(ss.active[ct])
        pool = pool or [t for t in universe_rows() if t != ct][:10]
        chosen = c2.multiselect("Up to 3 proxies / blends", pool, default=pool[:1], max_selections=3,
                                format_func=lambda p: pname(p, runs[ct]["picks"] if ct in runs else []), key=f"cmp_p_{ct}")
        if chosen:
            cum, stt = manual.compare(ct, chosen)
            if cum.empty:
                st.caption("Not enough overlapping history to compare.")
            else:
                f2 = go.Figure()
                for i, col in enumerate(cum.columns):
                    f2.add_trace(go.Scatter(x=cum.index, y=cum[col], name=col,
                                            line=dict(width=3.5 if i == 0 else 2.5, color=(NAIVE_COLOR_DARK if is_dark() else NAIVE_COLOR_LIGHT) if i == 0 else None)))
                f2.update_layout(template=plotly_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=380, margin=dict(t=20, l=10, r=10, b=10), yaxis_title="Growth of 100",
                                 legend=dict(orientation="h", y=-0.15), hovermode="x unified", hoverlabel=hover_style(),
                                 colorway=["#E8590C", "#2563EB", "#16A34A", "#9333EA"])
                st.plotly_chart(f2, width="stretch", theme=None)
                for c in ("Correlation", "Beta"):
                    stt[c] = stt[c].map(num)
                for c in ("Tracking error", "Total return"):
                    stt[c] = stt[c].map(pct)
                st.dataframe(stt, hide_index=True, width="stretch")

# ------------------------------------------------------------------ audit log
with tab_audit:
    st.subheader("Agent decision audit log")
    st.caption("Every tool call, guardrail action, PM override and final decision, read live from MongoDB `proxy_decisions`.")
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
        st.dataframe(runs_tbl, hide_index=True, width="stretch")
        rid = st.selectbox("Inspect run", runs_tbl["run_id"])
        kinds = st.multiselect("Step kinds", sorted(log["kind"].unique()), default=sorted(log["kind"].unique()))
        sel_ = log[(log["run_id"] == rid) & log["kind"].isin(kinds)].sort_values("step")
        st.dataframe(sel_[["step", "kind", "name", "data", "ts"]], hide_index=True, width="stretch")
