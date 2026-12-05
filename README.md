# ProxyPilot AI

AI proxy picker for portfolio backtests. Built for portfolio managers at wealth management firms.

## Problem
A 10-year backtest breaks when a holding has no 10-year history: recent IPOs (ARM, 2023), private
companies (Anthropic) and new ETFs. Today tools either truncate the whole backtest to the shortest
history, or the PM picks proxies by hand with no evidence trail.

## Solution
Enter a portfolio. ProxyPilot AI finds the holdings with missing history, proposes 10 ranked,
same-sector proxies for each, lets the PM review, override or blend them, and shows the 10-year
backtest with the proxied periods clearly marked **"Hypothetical — includes proxy data"**.

## Key features
- **10 diverse proxies per holding**: always 10, at least one each of peer / sector ETF / thematic ETF /
  broad-market / blend, at most 4 single-stock peers spread across sub-industries.
- **Blends**: auto-fitted 2-ticker blends (constrained regression) and **manual blends** of 2-3 tickers
  with correlation, tracking error and beta against the holding.
- **PM review and overrides**: pick any proposed proxy or edit it; every change is logged with old and new values.
- **Naive vs proxied chart**: shaded hypothetical periods, range buttons (1M ... Max), metric cards (CAGR, volatility, max drawdown, % proxied).
- **Comparison tool**: overlay up to 3 proxies/blends on a holding's real returns, with a stats table.
- **Audit log**: every tool call, guardrail action, PM override and final decision, read live from MongoDB.

## Architecture
- `app.py`: Streamlit UI only (Plotly charts, light/dark/system theme).
- `proxy/data.py`: yfinance download (`auto_adjust=True`), parquet cache, monthly total returns. Returns are spliced, never prices.
- `proxy/universe.py`: ~155 liquid US stocks and sector/thematic ETFs with sector and industry.
- `proxy/agent.py`: Claude tool-use loop (`find_candidates`, `get_stats`, `fit_blend`, `web_research`, `run_backtest`, `submit_ranking`) with an automatic deterministic fallback.
- `proxy/tools.py`: tools scoped to one target per run. `proxy/manual.py`: manual blends and comparison.
- `proxy/guardrails.py`, `proxy/audit.py`, `proxy/backtest.py`, `proxy/candidates.py`.
- **MongoDB** (db `proxypilot`): `universe`, `prices` (monthly returns), `proxy_decisions` (audit log).

## Guardrails (plain Python, applied after the model answers)
Same sector only (one labeled broad-market fallback) · blend legs capped at 20-80% · near-duplicates
(correlation > 0.95) dropped · top 10 must be diverse · confidence capped by evidence (private
targets max 0.35; below 0.60 flagged "needs PM review") · sources limited to URLs the search actually returned.

## Sponsor tools
- **MongoDB Atlas**: candidate universe, price mirror, and the decision audit log.
- **You.com Search API** (`/v1/search`): research on private/new companies and reason snippets with cited sources.
- **Coder**: the workspace everything was built and demoed in; Coder AI Bridge is supported for Claude access.

## Run it
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export MONGODB_URI=... YDC_API_KEY=...        # or put them in .env
# optional LLM: ANTHROPIC_API_KEY, or ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN (Coder AI Bridge)
.venv/bin/python -m proxy.universe             # load the universe into MongoDB
.venv/bin/python scripts/warm_cache.py         # cache prices (run once, before the demo)
.venv/bin/python -m pytest -q
.venv/bin/streamlit run app.py
```

## Limitations
- The **live Claude agent was not run today** (no API key or working AI Bridge). All demo runs use the
  automatic fallback: correlation ranking, with reasons written from the stats plus You.com snippets.
- **Holdout validation** (hide 5 years, rebuild with the proxy, report a confidence score) is not built.
- Proxies are statistical stand-ins, not real history; results are hypothetical.
- Sector/industry for tickers outside the universe is entered by hand.

## Next steps
Run and tune the live agent, build the 5-year holdout confidence score, add more sector coverage
and international tickers, and export a PM-ready report of the chosen proxies and the audit trail.
