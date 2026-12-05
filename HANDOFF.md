# HANDOFF — ProxyPilot AI (hackathon: demo video 14:30, final 16:30)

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

## 3b. Session update (Linux Coder workspace, not the Mac)
Run here: `.venv/bin/python` (3.14), env vars come from the workspace (MONGODB_URI, YDC_API_KEY); no `.env` needed.
- **Data**: `scripts/warm_cache.py` ran fine (Yahoo reachable): 155 parquet files in `data/cache/` (gitignored, re-run on a new machine);
  only ANTHROPIC has no data. It now also mirrors monthly returns to Mongo `proxypilot.prices` (`--mirror-only` skips Yahoo).
- **LLM**: `agent.py` uses Coder AI Bridge when `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` are set (or `ANTHROPIC_API_KEY`);
  model override via `ANTHROPIC_MODEL`. Not verified live: neither is set in this workspace, so every run here used the
  automatic fallback. Fallback picks get reasons from stats + a You.com snippet (`enrich_reasons`), never empty.
- **You.com**: `tools.py:web_research` now calls `GET https://api.you.com/v1/search` (header `X-API-Key`, parses `results.web[]`); verified live
  ("Anthropic competitors" -> 200). URLs show under "Sources:" per proxy in the UI.
- **UI (`app.py`)**: sidebar multiselect over the Mongo universe + "Add a ticker not in the list" (ANTHROPIC preloaded), editable weights table
  (must be 100%, Equal weight / Normalize buttons); deterministic toggle removed. "None None None" bug = Streamlit magic rendering the bare
  `infos.__setitem__(...)` / `unresolved.append(...)` expression; fixed, and all optional fields go through `txt()`.
  Agent trace now only in the collapsed expander "How the agent decided". Per holding: top-10 table (click a row = active proxy),
  "Edit proxy / build a blend (1-3 tickers)" editor (swap ticker, change weights, live corr/TE/beta, warns on other sector or leg >80%, blocks if weights != 100%),
  Plotly range buttons (1M 6M YTD 1Y 5Y 10Y Max), and a "Compare proxies" section (holding vs up to 3 proxies/blends over the overlap).
- **PM overrides** are logged to `proxy_decisions` as kind `pm_override`, name "PM override", data `{field, old, new, note}` (`audit.log_override`).
- New: `proxy/manual.py` (evaluate/compare), blend ids `BLEND:A@0.5000+B@0.3000+C@0.2000` (old `BLEND:A+B:w` still parsed; `tools.parse_legs`).
- Tests: 22 pass (`tests/test_manual.py` added). App verified headless with Streamlit AppTest (no exceptions, ANTHROPIC + ARM flow).
- Not done/unverified: `proxy/validate.py` holdout score; chart/range buttons not eyeballed in a browser; table row-click and blend-editor
  buttons are not covered by AppTest; Y axis does not rescale to the selected range.

## 3c. Final pre-recording changes (tag `demo-safe` = state before these)
- `guardrails.py`: always exactly 10 proposals (fill order: more blends of top picks, near-duplicates allowed, labeled out-of-sector ETFs);
  one of each of peer/sector_etf/thematic_etf/broad_market/blend; max 4 peers, spread across sub-industries first.
- `app.py`: selecting a proxy row reruns at once (chart updates); weights auto-rebalance when a ticker is added/removed, calm blue hint if manual
  weights != 100; "How the agent decided" expander, "Review" and "Active" (the moving dot) columns removed; dark orange theme
  (`.streamlit/config.toml`), steps 1 Build portfolio / 2 Review proxies / 3 Results, metric cards, visible "Hypothetical" banner.
- Rollback: `git checkout demo-safe`.

## 4. Known issues and gaps
- **The live Claude agent has never run** (no key; AI Bridge may return 502 = admin issue). Every run falls back (`mode: fallback`).
- Prices: parquet cache is the source of truth; Mongo `prices` is only a mirror of monthly returns.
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
