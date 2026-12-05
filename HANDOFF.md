# HANDOFF — ProxyPilot (hackathon: demo video 14:30, final 16:30)

## 1. Project and demo story
PMs enter a portfolio. Holdings lacking 10y history (ARM = 2023 IPO, Anthropic = private) get
backfilled with AI-chosen, same-sector proxies. An agent returns a top 10 per holding; the PM reviews
and switches. A chart compares naive (truncated) vs proxied 10y backtest, proxied periods shaded and
labeled "Hypothetical — includes proxy data". Demo portfolio: 40% SPY, 25% NVDA, 20% ARM, 15% Anthropic.
Judging: agent autonomy within safe limits + sponsor tools (MongoDB, You.com). Read `CLAUDE.md` first.

## 2. Current state
| File | Purpose | Status |
|---|---|---|
| `proxy/db.py` | MongoDB client (db `proxypilot`), `ping()` | works |
| `proxy/data.py` | yfinance download (auto_adjust) -> `data/cache/*.parquet`, monthly returns, history start, 10y window | works; private tickers never hit Yahoo |
| `proxy/universe.py` | `data/universe.csv` (155 rows) <-> Mongo `universe`; `PRIVATE_COMPANIES` (Anthropic); `resolve_info` | works; Mongo loaded |
| `proxy/candidates.py` | same-sector, >=10y filter; corr / tracking error / beta over overlap | works (tested manually); app uses `tools.py` instead |
| `proxy/backtest.py` | `splice_returns`, `portfolio_returns` (monthly rebalance), `metrics`, `max_drawdown`, `assemble` (naive vs proxied) | works, unit-tested |
| `proxy/tools.py` | `ToolBox` (scoped to one target) + `TOOL_SCHEMAS`: find_candidates, get_stats, fit_blend, web_research, run_backtest | all but web_research verified |
| `proxy/guardrails.py` | `enforce()`: hard rules applied after the LLM | works, unit-tested |
| `proxy/agent.py` | Claude tool-use loop + deterministic fallback; logs every step | loop tested with a FAKE model only |
| `proxy/audit.py` | writes/reads Mongo `proxy_decisions` | works |
| `app.py` | Streamlit: portfolio, missing-history panel, proxy dropdowns, chart, Agent trace, Audit log tab | runs headless via AppTest in deterministic mode; not eyeballed in a browser |
| `scripts/warm_cache.py` | caches all universe tickers + demo | was run by the user in another terminal; cache had 155 files |
| `tests/` | 17 pytest checks (splicing, drawdown, assemble, guardrails, agent loop with fake client, fallback) | all pass |

Not built: `proxy/validate.py` (5-year holdout confidence score — a core CLAUDE.md feature), `research.py`
(web research lives inside `tools.py`), blend stretch UI. `run_backtest` tool does a small first-half holdout only.

## 3. Decisions and why
- **Guardrails in Python, after the model answers** — prompts can't be trusted for hard rules; also
  runs on the fallback ranking, so rules hold with or without an LLM.
- **Same sector only**; exactly one broad-market ETF allowed, labeled "Broad-market fallback (outside sector)".
  For targets that are themselves Broad Market (SPY) the cap is lifted.
- **Blend** = 2 same-sector legs, constrained OLS (w + (1-w) = 1, closed form), clamped to 20-80%. Private
  target (no overlap) => 50/50. Id format `BLEND:A+B:0.74` (weight on A); `proxy_returns()` resolves it.
- **0.95 rule**: drop a candidate with corr >0.95 vs an already-chosen pick, in rank order (e.g. SOXX
  dropped for SMH). Blend is exempt vs its own legs, otherwise blends would nearly always be dropped.
- **Top 10 coverage**: one each of peer / sector_etf / thematic_etf / broad_market / blend, deterministic
  backfill from correlation ranking; if the universe can't supply a type it is reported as a gap, not faked.
- **Confidence** = max(0,corr) * min(1, overlap_months/36); agent's own number can only lower it.
  No overlap (private) => capped at 0.35. `<0.60` or no overlap => "needs PM review".
- **Sources**: only URLs that web_research actually returned survive (anti-hallucination).
- **Fallback ranking**: same industry first, then correlation; broad-market last. Used if no key / API error / forced.
- **Naive line** drops holdings with no price data (Anthropic) and renormalises weights.
- **Mongo (db `proxypilot`)**: `universe` (_id = ticker; type, sector, industry, description),
  `proxy_decisions` (run_id, target, step, kind, name, ts, data), plus a leftover `healthcheck`.
- Splice RETURNS never prices; monthly total returns; current partial month dropped.

## 4. Known issues and gaps
- **`ANTHROPIC_API_KEY` in `.env` is a 10-char placeholder (`sk-ant-...`)** -> 401. The live agent has never
  run; every run currently falls back (`mode: fallback`). Get a real key first; then test ARM and ANTHROPIC.
- **You.com**: the key works, but `tools.py:web_research` still calls the OLD endpoint
  `https://api.ydc-index.io/search` and parses `hits`. Switch to `GET https://api.you.com/v1/search`
  with header `X-API-Key`, and adapt response parsing (check the actual JSON shape). It currently
  degrades silently to empty results.
- **Prices are not stored in MongoDB**, only parquet in `data/cache/` (gitignored). The sponsor story is
  weaker without it; optional: mirror monthly returns into a `prices` collection.
- Mongo `proxy_decisions` gets one insert per step (~0.1s each); fine for now.
- Reasons for fallback/backfilled picks are templated text, not LLM prose.
- Anthropic's sector/industry are hardcoded presets (Technology / Software - Infrastructure).
- Unknown tickers need manual sector/industry in the UI; no yfinance lookup.
- Python is 3.13 in the venv (CLAUDE.md says 3.11); everything works.
- `.env` is gitignored (keys: ANTHROPIC_API_KEY, MONGODB_URI, YDC_API_KEY); copy it by hand.
- Streamlit's chart/layout has not been visually reviewed; check the shading and annotation in a browser.

## 5. Setup and run (macOS; never plain `python`/`pip`)
```
git clone https://github.com/veroonika122/agentic_finance_hack && cd agentic_finance_hack
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# copy .env in (ANTHROPIC_API_KEY, MONGODB_URI, YDC_API_KEY)
.venv/bin/python -m proxy.db                      # Mongo ping
.venv/bin/python -m proxy.universe                # load data/universe.csv into Mongo
.venv/bin/python scripts/warm_cache.py            # fill data/cache (run once, before recording)
.venv/bin/python -m pytest -q                     # 17 tests
.venv/bin/streamlit run app.py
```
`requests` comes with yfinance. Tests use the local cache and skip if it is cold; they never hit Mongo or the API.

## 6. Next 45 minutes (priority order)
1. Real `ANTHROPIC_API_KEY`; run the agent on ARM and ANTHROPIC; read the trace; tune `SYSTEM` in `agent.py`.
2. Fix `web_research` to the You.com v1 endpoint; confirm ANTHROPIC results show real URLs as sources.
3. Run the app in a browser with the demo portfolio; fix chart/UI problems; rehearse the demo flow.
4. Build `proxy/validate.py` (hide first 5y of a full-history stock, rebuild with the chosen proxy, report
   correlation + tracking error) and show it as a confidence score in the UI.
5. Re-run `warm_cache.py` if needed; confirm the demo works offline (Wi-Fi off) from cache.
6. Optional: store prices in Mongo; blend picker in the UI; README with architecture.
