# ProxyPilot AI — AI proxy picker for portfolio backtests

## What we're building (hackathon, demo video due 14:30, final deadline 16:30)
A tool for **portfolio managers at wealth management firms**. A PM enters a portfolio
(tickers + weights). Some holdings don't have 10 years of history (recent IPOs like ARM,
private companies like Anthropic, new ETFs). Today, tools either cut the backtest down to
the shortest history or the PM picks proxies by hand. Our tool:

1. Detects which holdings are missing history in the 10-year window.
2. An AI agent proposes the top 10 ranked proxies per holding, **same industry only**,
   each with a one-line explanation. It defaults to proxy #1.
3. The PM can review and switch to any other proxy.
4. Shows a chart: **naive (truncated) backtest vs. proxied 10-year backtest**, with the
   proxied periods shaded.
5. Validation: hide the first 5 years of a stock with full history, rebuild them with the
   chosen proxy, and report correlation and tracking error as a confidence score.

Stretch goal (only if time allows): blend 2 proxies with regression weights.

## Stack (keep it simple — no new frameworks)
- Python 3.11, Streamlit for the UI, Plotly for charts
- yfinance for prices (use `auto_adjust=True` so returns include dividends and splits)
- Anthropic Python SDK for the agent (model: `claude-sonnet-5-5`; key in env var `ANTHROPIC_API_KEY`)
- Cache every downloaded price series to `data/cache/*.parquet` so the demo never waits on
  or gets rate-limited by Yahoo

## File layout
- `app.py` — Streamlit UI only, no business logic
- `proxy/data.py` — price download + cache, monthly total returns, history start date
- `proxy/universe.py` — candidate universe: a CSV of ~150 liquid US stocks and sector/thematic ETFs with sector and industry (`data/universe.csv`)
- `proxy/candidates.py` — filter the universe to the same sector/industry, keep only those with ≥10y history, compute stats over the overlap (correlation, tracking error, beta)
- `proxy/agent.py` — Claude call: given the target + candidate stats, return JSON with the top 10 ranked proxies + reasons. **Deterministic fallback ranking (by correlation) if the API fails or no key is set.**
- `proxy/backtest.py` — splice proxy returns before inception (splice RETURNS, never prices), portfolio returns with monthly rebalance, metrics (CAGR, volatility, max drawdown, Sharpe)
- `proxy/validate.py` — holdout test
- `tests/` — a few pytest checks on splicing and metrics

## Rules
- Monthly returns throughout. Total returns, not raw prices.
- Proxies must share the target's sector (hard filter), and preferably its industry.
- Private companies (no price data at all, e.g. Anthropic): there's no overlap to compute
  correlation, so the agent ranks on business similarity alone and says so in the
  explanation. Mark these as low-confidence.
- Every chart showing proxied data must shade the proxied region and carry the label
  "Hypothetical — includes proxy data".
- The demo must work offline from the cache. Run `python scripts/warm_cache.py` before recording.

## Demo portfolio
40% SPY, 25% NVDA, 20% ARM (IPO Sept 2023), 15% Anthropic (private)

## Environment rules (this Mac)
- Always use `.venv/bin/python` and `.venv/bin/pip` — never plain `python`/`pip` (conflicting system Python and conda).
- Load env vars with `load_dotenv(".env")`. MongoDB is set up; `MONGODB_URI` in `.env` works (`proxy/db.py`).
- You.com research is not working yet — do not build `research.py` for now.

## Agent & guardrail rules (judging: agent autonomy within safe limits; sponsor tools MongoDB + You.com)
- `proxy/agent.py` is a Claude tool-use loop. The model chooses which tools to call and in what order:
  `find_candidates` (MongoDB universe), `get_stats`, `fit_blend`, `web_research` (You.com), `run_backtest`,
  plus terminal `submit_ranking`. Tools live in `proxy/tools.py`, scoped to ONE target per `ToolBox`.
- Guardrails are plain Python in `proxy/guardrails.py`, applied AFTER the model answers and never delegated to
  the prompt. The LLM proposes; code disposes:
  1. Same sector only; at most ONE broad-market ETF, labeled as an out-of-sector fallback.
  2. No blend weight above 80% (clamped to 20–80%).
  3. Drop any candidate correlated >0.95 with an already-chosen pick (a blend is exempt vs. its own legs).
  4. Top 10 must include at least one each of peer / sector_etf / thematic_etf / broad_market / blend
     (deterministic backfill; if the universe can't supply a type, report it as a gap, never fake it).
  5. Every pick has a confidence score, capped by evidence (agent self-confidence can only lower it);
     confidence <0.60 or no price overlap => flagged "needs PM review". Private targets cap at 0.35.
  6. Only URLs actually returned by `web_research` may appear as sources.
- Every agent step, tool call, guardrail action and final decision is logged to MongoDB `proxy_decisions`
  (`proxy/audit.py`), shown in the app's "Agent trace" panel and "Audit log" tab. Logging is best-effort and must
  never break a run.
- `web_research` (You.com) must degrade to empty results, never raise. Falls back to deterministic correlation
  ranking (guardrails still apply) if the Anthropic API fails or no key is set.
- Don't run `scripts/warm_cache.py` from the agent session if the user is running it elsewhere.
- Extra files beyond the layout above: `proxy/tools.py`, `proxy/guardrails.py`, `proxy/audit.py`.
