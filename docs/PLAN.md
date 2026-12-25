# BTC Volatility Regime Predictor — Project Plan

*2026-12-07 · Deadline: 2027-01-03 (SWE402 Data Mining coursework) · Scope: BTC only*

## 1. Goal

Forecast BTC's **volatility regime for the next 7 days** (calm / normal / turbulent) once a day. The forecast feeds an AI agent that combines it with retrieved risk-management documents to advise a trader. The agent also has a regime-split backtest as an action tool.

- **Why volatility, not direction:** earlier work found daily direction close to unpredictable. Volatility clusters and is forecastable; HAR beat its baselines out of sample.
- **Out of scope:** other coins, price direction, hourly regimes, and free-form strategy *code* (the LLM writes rules in the whitelisted language of section 7, never Python).

## 2. Data

| Source | File(s) in `data/raw/` | Coverage (UTC) | Use |
|---|---|---|---|
| BTCUSDT 1h | `binance_btcusdt_1h_2017_2020.parquet` + `binance_btcusdt_1h.parquet` | 2017-08 → 2026-11-23 | Target, price features |
| Deribit DVOL 1h | `deribit_btc_dvol_1h.parquet` | **2021-03-24** → 2026-11-23 | Implied-vol features |
| Funding (8h) | `binance_btcusdt_funding.parquet` | 2020-01 → 2026-11-23 | Leverage feature |
| OI 5m | `binance_btcusdt_metrics_5m.parquet` | 2020-09 → 2026-11-23 | Leverage feature (drop OI == 0 rows) |
| FOMC calendar | `macro_calendar.csv` | — | Event feature (scheduled meetings only) |

**Cleaning rules**
- Use complete hours only (`is_complete_hour`) and remove duplicate timestamps.
- An hourly bar belongs to the day of its `open_time`, so the 23:00 bar belongs to day t. Assert that a normal day has 24 bars, 00:00–23:00.
- Build a **complete daily calendar** (every date present, gaps as NaN), so a lag of 7 rows always equals 7 days.
- Report gaps; don't fill them.

## 3. Target

`y_t` = the regime of BTC realised volatility over **days t+1 … t+7**.

- **Daily RV** = 24 × mean(r²) over complete hourly log returns. A day with **< 20 complete hours = missing**, so outages don't fake calm days. The 7-day target RV = the mean daily RV over t+1 … t+7.
- **Cut-offs (trailing 365 days):** c₁ and c₂ are the 33rd and 67th percentiles of the 7-day RV windows that **ended on or before day t**.
- Classes: 0 = calm (below c₁), 1 = normal, 2 = turbulent (above c₂).
- **No dead zone.** Phase 1 measures the label transition matrix. If labels flip more than about once a week, the target is revisited at the phase 1 gate.

**Clustering check (phase 1, step 7).** A GMM on the dev volatility features, K = 2…6, chosen by BIC, with each cluster profiled (mean vol, run length, share of days). It **checks** the rule-based labels; it never replaces them. The target stays at 3 classes whatever K is found.
- **Agreement** means: once the clusters are sorted by mean volatility, the crosstab with the rule labels is **diagonal-dominant** (low-vol clusters are mostly calm days, high-vol clusters mostly turbulent days).
- Tiny or short-lived clusters are read as fat-tail clusters, not regimes. If the clusters split on something other than volatility level (e.g. crash vs rally), that is reported as a limitation and a future improvement.

## 4. Features (14, all known at 00:00 UTC closing day t)

Volatility-level features are **relative**: each is measured against its own trailing 365-day median (`rel_` prefix). The target is relative to the past year, and BTC volatility has fallen since 2024, so absolute levels would drift between dev (2021–24) and test (2025–26).

| Group | Feature | Intuition |
|---|---|---|
| A. HAR core | `rel_log_rv_d`, `rel_log_rv_w` (7-day mean), `rel_log_rv_m` (30-day mean) | Day, week and month traders each react to their own window |
| B. Jumps / asymmetry | `jump_share` = max(RV − BPV, 0) / RV | One wick or steady chaos? (rough with 24 hourly bars) |
| | `down_share` = RV⁻ / RV | Sell-offs breed more vol than rallies |
| C. Price path | `ret_7d`, `ret_30d`, `drawdown_30d` | Vol rises after falls (leverage effect) |
| D. Options | `rel_log_iv` (DVOL ÷100, squared, ÷365, log; relative) | The market's own forward-looking forecast |
| | `vrp` = log IV − log RV_w | Fear premium |
| | `dvol_chg_7d` | Is fear building? |
| E. Positioning | `funding_7d`, `oi_chg_7d` | Crowded leverage = liquidation fuel |
| F. Calendar | `fomc_next_7d` | A scheduled event is coming |

**Look-ahead guards:** DVOL, OI and funding use the last value **before** 00:00 of day t+1. Changes over 7 days are computed on the complete daily calendar. FOMC uses scheduled dates only.

**Common evaluation set:** every rung is scored on exactly the same days, namely those where **all** features exist. Phase 1 reports how many days this drops.

## 5. Data split

```
2020-04 → 2021-04-24     WARM-UP: price data only, used to compute the first features
                         and the first trailing-365-day cut-offs. Not used as training rows.
2021-04-24 → 2024-12-24  DEVELOPMENT: all choices and tuning
   Fold 1: train 2021-04 → 2022-12 | validate 2023 H1 (Jan–Jun)
   Fold 2: train 2021-04 → 2023-06 | validate 2023 H2 (Jul–Dec)
   Fold 3: train 2021-04 → 2023-12 | validate 2024 H1
   Fold 4: train 2021-04 → 2024-06 | validate 2024 H2
   (7-day embargo before every validation block)
   — 7-day embargo —
2025-01-01 → 2026-11-16  BTC TEST: run ONCE, after every choice is frozen
                         (the final model is retrained on all development data)
```

- **Expanding folds:** no data is wasted. Each half-year that is quizzed becomes training data for the next fold.
- **Embargo:** a target looks 7 days ahead, so a 7-day gap stops training labels from overlapping validation or test.
- **Caveat:** BTC 2025–26 was looked at in earlier projects, though with different models and targets. The test is untouched *for this project*, not truly unseen. This is stated in the report.

## 6. Models and scoring (pre-registered)

| Rung | Model | Features |
|---|---|---|
| 0a | Climatology: ⅓ / ⅓ / ⅓ | — |
| 0b | **Probabilistic persistence:** a transition table P(next regime \| last 7 days' regime), learned on the training fold | — |
| 1 | HAR-RV (OLS on log RV_{t+1..t+7}) → probabilities (formula below) | log RV d/w/m |
| 2 | Multinomial logistic regression | A + B + C |
| 3 | Multinomial logistic regression | A–F |
| 4 | LightGBM | A–F |

**HAR → probabilities.** OLS gives ŷ = predicted log RV, with residual standard deviation σ from the training fold. Then:
- P(calm) = Φ((log c₁ − ŷ) / σ)
- P(turbulent) = 1 − Φ((log c₂ − ŷ) / σ)
- P(normal) = 1 − P(calm) − P(turbulent)

Φ is the standard normal CDF.

**Tuning (dev folds only, chosen by mean log loss over all 4 folds; no early stopping):**
- Logistic regression: C ∈ {0.01, 0.1, 1, 10}.
- LightGBM: a 12-combination grid. max_depth ∈ {2, 3}, num_leaves ∈ {4, 8}, n_estimators ∈ {50, 100, 150}; fixed min_child_samples = 50, learning_rate = 0.05, colsample_bytree = 0.7, reg_lambda = 1.
- Estimation window: expanding.
- **Plateau rule (one-standard-error):** within each tuned model, take every setting whose mean dev log loss is within 1 standard error (across the 4 folds) of the best, and pick the simplest. Simplest = smallest C for logistic regression; for LightGBM, the lowest max_depth, then num_leaves, then n_estimators. The champion rule between rungs is unchanged.

**Implementation details (fixed at the phase 1 gate, before any model was run)**
- **Embargo in code:** training rows are dated ≤ validation start − 8 days, so their targets end before validation starts.
- **Rows:** only common-evaluation-set rows, for training and scoring. No imputation is needed, and every rung sees identical days.
- **Scaling (logistic regression):** a standard scaler is fitted on each training fold only and applied to its validation block. It is not a rolling scaler: drift is already handled by the `rel_` features.
- **Rung 0b:** add-one (Laplace) smoothing on the transition table, so an unseen transition cannot give infinite log loss.
- **Rung 1:** σ is the residual standard deviation on the training fold only.
- **Hysteresis trigger:** the champion's predicted calls switch more often than the labels do on dev (0.98 per week).
- **Test refit:** every rung is retrained on all dev common-set rows with its tuned settings.
- **Bootstrap:** circular block bootstrap of the daily log-loss difference (champion − 0b), 2,000 resamples, 95% two-sided CI. Pass if the upper bound is < 0.
- **Seeds:** fixed at 42 for LightGBM and the bootstrap.

**Metrics**
- **Primary:** multi-class log loss.
- **Secondary:** RPS (ranked probability score, which respects calm < normal < turbulent), balanced accuracy, calibration plot, switch rate, and a check for bimodal outputs (high P(calm) and P(turbulent) together).
- **Per-class results** (added at the phase 1 gate, before any model was run): recall, precision and log loss for calm, normal and turbulent separately. Reporting only; they do not affect model selection or the pass rule.

**Champion rule:** the rung with the lowest mean dev log loss becomes the **champion**. Only the champion gets the formal test.

**Pass rule:** the champion passes if its BTC-test log loss beats rung 0b, with a 95% **block-bootstrap** CI of the improvement that excludes 0. Blocks are 30 days; 7 and 60 days are reported as a sensitivity check. The other rungs are reported descriptively. Results are reported whatever they are.

**Hysteresis** (only if the dev switch rate is high): enter turbulent at P > 0.60, leave at P < 0.40. It affects only the hard regime calls, the switch rate and the backtest, never log loss or model selection. When it applies, a non-turbulent call is the more likely of calm and normal (this tie-break was written in B6, after the dev results; it never affects log loss, selection or the pass rule).

## 7. Regime-aware backtest (the agent's action tool)

**Purpose:** test whether sizing a position by the regime forecast helps after fees, and give the agent a safe backtest tool. Finding a profitable strategy is **not** a goal of this project; the strategies are only test vehicles.

*Pre-registered on 2026-12-14, before any backtest. Condensed on 2026-12-15 after the results; the full original text is in git at tag `phase3-frozen`.*

**The tool**
- **Engine:** our own, in `src/backtest/`, with futures accounting. Signals come from a closed bar and act at the next open, so there is no look-ahead.
- **Config:** one TOML file (or the same fields as JSON) per run, validated by a schema and stored with a hash, so every result can be reproduced.
- **Rules, not code:** strategies are text rules checked against a whitelist. No user or LLM code ever runs.
- **Market:** BTCUSDT futures, long and short, at most 1× size, 1h / 4h / 1d bars. Fee 0.06% per side. No funding or slippage (a stated limitation).
- **Output:** return, risk, drawdown and trade metrics against buy & hold, split by predicted regime, as a JSON-ready report.

**Forecasts used:** out-of-sample only. Day t's forecast sizes day t+1, starting 2023-01-02.

**Sizing rules** (position multiplier, each also run with the persistence baseline in place of HAR):

| Rule | Multiplier |
|---|---|
| A | 0.5 if the call is turbulent, else 1 |
| B | 1 − P(turbulent) |
| C | P(calm) + 0.5·P(normal) + 0.25·P(turbulent) |
| D | min(1, target vol ÷ forecast vol) |
| E, F, G | Mirrors of A, B, C that shrink in calm instead (amendment 1) |
| Oracle | Rule A with the realised regime: a perfect-forecast reference, not tradable |

**Test design**
- **Choose** one HAR rule on 2023-01-02 → 2024-12-24 by net Sharpe, on one fixed reference strategy (EMA 20/50). Ties within 0.05 go to the simplest rule.
- **Judge** it **once** on 2025-01-01 → 2026-11-16. "Helped" = higher net Sharpe **and** smaller max drawdown than no sizing, with a 30-day block bootstrap CI.
- **Amendment 1 (2026-12-15):** rules E-G were added after seeing the 2023-24 results and before any sized run on 2025-26, so they are exploratory. Rule A stayed the primary judgement and F was the secondary one.

**Gate (passed):** hand-calculated example matches; no look-ahead; reconciles with `backtesting.py`; forbidden rules are rejected.

**Result (run once, 2026-12-15): regime sizing did not help.**

| 2025-01-01 → 2026-11-16 | Sharpe | Max drawdown | Sharpe difference, 95% CI |
|---|---|---|---|
| No sizing | 0.48 | −42.8% | |
| Rule A (primary) | 0.31 | −41.8% | −0.17 [−0.45, +0.12] |
| Rule F (exploratory) | 0.28 | −32.3% | −0.19 [−0.68, +0.29] |

- Both rules cut the drawdown but lowered the Sharpe. Even the Oracle did worse than no sizing, so a better forecast would not have rescued rule A.
- **Disclosure:** unsized 2025-26 returns were viewed on 2026-12-14, before amendment 1, from a quick script that was wrong (about +4% for the reference; the engine's correct figure is +22.6%).

## 7b. Additional idea tests (phase 3b)

Run on 2026-12-15 **after** the section 7 result, which they do not change. Parameters and pass criteria were fixed before each run on this data. 0.06% fee per side.

| Idea | 2020-06 → 2024-12 net return (Sharpe) | 2025-26 net return (Sharpe) | Outcome |
|---|---|---|---|
| Volatility compression, 4h | +70.4% (0.65) | +1.3% (0.12) | Kept as an app example |
| Channel breakout, 1h | −62.3% (−0.52) | −2.6% (0.07) | Dropped |
| Liquidity sweep reversal, 1h | −31.7% (−0.64) | −5.3% (−0.17) | Rejected: no effect against matched controls, and all nine settings lost money |

- **Regime sizing on the compression example:** rule A raised the Sharpe in both windows (1.36 → 1.45 on 2023-24; 0.12 → 0.28 on 2025-26), but neither gain is distinguishable from luck. Exploratory.
- **Not clean evidence:** 2025-26 prices were already seen in earlier testing, which also covered the first two ideas and rejected about 90 others. Some selection luck is expected.

## 8. App architecture

*Updated 2026-12-16.* Streamlit frontend → FastAPI backend → one Haystack agent with three tools → MongoDB.

**User flow**
1. The user describes a strategy in plain English.
2. The LLM turns it into a section 7 config. A validation error goes back to it, with a limited number of retries.
3. The app shows the parsed rules and the user **confirms** them.
4. The backtest runs. Its report already holds the split by HAR-predicted regime, the sizing comparison and small-sample warnings.
5. The live forecast for the next 7 days is fetched.
6. Relevant risk documents are retrieved.
7. The LLM explains the findings, citing sources.

**Tools**

| Tool | Does |
|---|---|
| **Predict** | Live 7-day regime forecast from the frozen HAR model, next to persistence |
| **Backtest** | Runs a confirmed config and returns the report |
| **Retrieve** | Finds passages in the risk documents, with title, page and URL |

**Roles:** numbers come only from the predict and backtest tools; explanations come from the retrieved documents; the LLM connects the two and never computes its own figures. It may show what a smaller size *would have* done, but must not present regime sizing as a proven improvement, because section 7 found it did not help.

**Backend (step 5b, 2026-12-23).** MongoDB holds three collections: `passages` (step 4c), `conversations` (every message, tool calls included, so a chat continues after a page reload) and `reports` (each full backtest report, saved once per conversation and strategy). Strategy drafts and their Confirm state are kept in the server's memory, so a restart means asking for the draft again. The hourly prices for backtests ship with the app as `data/processed/btcusdt_1h_usable.parquet` (2.6 MB: usable hours from 2020-04-01 to 2026-11-23, OHLCV only); backtest dates are fixed, so the file never needs updating. If the database is down, endpoints answer 503 "try again later".

**Frontend and Docker (step 6, 2026-12-23).** One Streamlit page (`src/frontend/app.py`) that talks only to the API: next week's regime in the sidebar (HAR call, HAR and persistence probabilities, disclaimer), the chat, a box per strategy draft with a "Confirm and run backtest" button (the only way to confirm), and each saved report with Plotly charts (growth of 1 and drawdown as a red line, both against buy and hold) plus tables for metrics, results by predicted regime, sizing rules and trades. The conversation id is kept in the page address, so a reload redraws the chat and its reports. No privacy notice: users bring their own Gemini key, so the tier and its terms are theirs. Docker: one image (`Dockerfile`, slim Python 3.12, about 1.5 GB because of the embedding runtime; the embedding model is downloaded while building) runs both the api and the frontend; `requirements-app.txt` lists only what the app needs. Compose starts mongo → api (loads the documents, then serves; healthy once `/health` answers) → frontend, all on 127.0.0.1 only. The user's `.env` holds only the key. Clean-start check (fresh volumes, 2026-12-23): ready in 86 s (54 s of it embedding the 306 passages; later starts skip this in about 1 s), then a cited document answer and a draft → Confirm → backtest with its report and charts worked through the real page. Docker Hub: images are tagged `fakedpotato/btc-regime-app:1.0` (compose project `btc-regime`); the push is done by the user (`docker login`, then `docker compose push api`). **Update (2026-12-25):** split into two images to match the brief, `fakedpotato/btc-regime-backend:1.0` (`Dockerfile.backend`, `requirements-backend.txt`) and `fakedpotato/btc-regime-frontend:1.0` (`Dockerfile.frontend`, `requirements-frontend.txt`, only `src/frontend` and `src/common`, no model, data or keys); the agent's prediction tool now calls the backend's own `GET /predict` over HTTP (`src/assistant/predict_client.py`, `PREDICT_API_URL`); push with `docker compose push api frontend`.

**Agent design (step 5a, 2026-12-22).** Four tools; the agent explains, the tools produce every number.

| Tool | Does | Called |
|---|---|---|
| `predict_regime` | Next week's regime, HAR next to persistence | Only when the user asks about the regime |
| `search_documents` | Cited answer from the 15 documents (step 4c) | Only when the user asks what the documents or the project say |
| `draft_strategy` | Checks a strategy written in the rule language and describes it in plain English; does not run it | When the user describes a strategy |
| `run_backtest` | Runs a draft and returns a summary of the report | Only after the user pressed **Confirm** in the app |

- **Confirmation is a button in the app**, recorded by code. The agent cannot confirm, even if the chat seems to say yes.
- **Fixed dates:** every backtest runs from 2023-01-02 to 2026-11-16, the days with out-of-sample forecasts, so the split by predicted regime is always available. Users cannot choose dates. This period includes the 2025-26 test, so these backtests describe the past and are not a clean test.
- **The agent sees a summary**, with numbers already formatted (e.g. "38.7%"); trades and the equity curve go to the screen only.
- **Number check:** every number in a reply must appear in a tool result or the user's message; one retry, then a warning is shown.
- **Limits:** at most 2 attempts to fix an invalid strategy, at most 8 steps per question.

**Live forecast** (`src/regime/`): nothing is trained at run time. HAR needs 30 days of daily volatility; the calm/normal/turbulent cut-offs need the trailing 365 days. The app ships the daily volatility history and downloads only the days after it ends, from Binance's public feed (no key). Only completed UTC days are used. If prices cannot be refreshed, a forecast up to 2 days old is shown with a warning; anything older is refused.

**Which model the app serves (fixed at the phase 2 freeze, before the test):** the frozen champion, whatever the test says, always shown next to the persistence baseline. It did not pass, so the app states plainly that its forecast has not been shown to beat persistence.

**Amendment 2 (2026-12-17): the app's turbulent warning.** The original smoothing rule (warn above P(turbulent) 0.60, stop below 0.40) caught 61% of turbulent weeks on 2023-24, against 81% for HAR's most likely regime. Nine settings were compared on 2023-24 only, and **0.50 / 0.35** was picked: 78% caught, 184 false alarms against 227, and 45 on/off switches against 107.
- **This is a post-test change.** The 2025-26 results for the original rule and for the most likely regime had already been seen and partly motivated it.
- **Decision rule, written before running 0.50 / 0.35 on 2025-26:** keep it only if it catches at least 90% of the turbulent weeks that the most likely regime catches, with fewer false alarms and fewer on/off switches. Otherwise the app shows the most likely regime. Because 2025-26 is used for this choice, its figures for the app's warning are descriptive, not a clean test.
- **Result (run once, 2026-12-17): the app shows the most likely regime.** 0.50 / 0.35 caught 115 of 178 turbulent weeks, 85% of the 136 caught by the most likely regime, so it failed the 90% condition. It did have fewer false alarms (133 against 160) and fewer on/off switches (33 against 89). Both were right about 46% of the time when they said turbulent, against 49% for persistence, which caught 84.
- **Unchanged:** the model, its probabilities, the failed test verdict, and the backtest, which keeps 0.60 / 0.40 so that the section 7 result stands.

**RAG**
- **Corpus (15 documents, all shipped with the app, nothing downloaded by users):** 8 public papers and bulletins whose licence allows sharing, in cleaned form; 4 summaries in our own words of papers that cannot be republished, with page references and links; and our own model card, model development notes and strategy cookbook. Sources and licences are listed in `src/rag/sources.json`.
- **Pipeline:** split by heading into 300-500 token chunks with metadata; local embeddings (FastEmbed); MongoDB vector search combined with keyword search; the LLM answers only from what was retrieved, with citations, and says so when nothing relevant is found.
- **Test set, written before any tuning:** 15 questions, 12 answerable and 3 that must be refused.

**RAG test result (run once, 2026-12-21, `docs/rag_test_results.json`): passed.** Search found the evidence in the top 5 for 10 of 12 answerable questions (missed: 9, which needs two papers, and 11). Every citation pointed to a retrieved passage, and all 3 trick questions were refused. Answers came from gemini-3.5-flash-lite (one from gemini-3.1-flash-lite).
- **Answer quality was not part of the pass mark.** Graded by hand against the expected answers: 5 correct, 5 partly correct (5, 7, 8, 9, 10) and 2 wrong. Question 1 was refused although the right passage ranked first, and question 11 named missing trading costs instead of overfitting. Answers 8 and 9 called full papers "our summary".
- Search settings (hybrid, top 5) were chosen on 6 separate practice questions before this run. Any change made after it is judged on practice questions only, and is reported as made after the test.

**Technology:** Haystack for both the RAG and the agent; Google Gemini API (free tier: gemini-3.5-flash-lite first, 15 requests a minute and 500 a day, with other models as fallbacks; key in `.env`, never committed; model list with fallback in `src/assistant/llm.py`); FastAPI (`/health`, `/predict`, `/ask`, `/chat`, a confirm endpoint for the Confirm button, `/conversations/{id}`, `/reports/{id}`; code in `src/api/`); MongoDB's `mongodb-atlas-local` image for documents, vectors and saved reports; Docker Compose, images on Docker Hub. **Privacy:** free-tier Gemini content may be used to improve Google's products, so the app tells users not to enter private information.

## 9. Timeline and gates

| # | Phase | Dates | Output | Gate |
|---|---|---|---|---|
| 0 | Setup | Dec 8 | `.venv`, this plan frozen | Plan approved |
| 1 | Data prep + EDA (2a) | Dec 8–11 | `notebooks/btc_vol_regime.ipynb`, Part A: quality checks, calendar, features, GMM clustering on vol features, regime profiles, label transition matrix, common evaluation set size | Labels persistent and sensible; clusters agree with rule-based labels |
| 2 | Models (2b) | Dec 12–17 | Same notebook, Part B: rungs 0–4 on dev folds → champion → test once → save model | **Hard freeze Dec 17**, results recorded against the pass rule |
| 3 | Backtest tool | Dec 14–18 | `src/backtest/` + config schema; notebook Part C: sizing rule chosen on 2023–24, judged once on 2025–26 | Hand check, no-look-ahead test, reconciles with `backtesting.py` |
| 4a | Live forecast | Dec 16–17 | `src/regime/`, daily volatility history shipped with the app | Reproduces the saved test forecasts |
| 4b | Gemini + agent check | Dec 17 | One Haystack agent calling one tool through Gemini | Tool call works; free-tier limits checked |
| 4c | RAG (2c) | Dec 18–20 | Documents, chunks, embeddings, MongoDB retrieval, 15 test questions | Right passage in the top 5 for ≥ 10 of 12; all citations real; all 3 refusals correct |
| 5a | Agent (2d) | Dec 21–23 | Three tools, confirm step | Full flow works, including invalid strategies |
| 5b | API + database (2d) | Dec 23–25 | FastAPI endpoints, reports saved in MongoDB | All endpoints tested |
| 6 | Frontend + Docker (2e) | Dec 27–30 | Streamlit, Compose, Docker Hub | Starts with one command on a clean machine |
| 7 | Report + video | Dec 30–Jan 3 | PDF report, video ≤10 min | — |

## 10. Known risks and limitations

- **Small sample:** about 1,340 dev days, or about 190 independent weekly blocks. LightGBM may overfit, so logistic regression may tie or win.
- **Turning points:** sudden shocks (LUNA, FTX) give no warning, so the model will be late to flag new turbulence.
- **Jumps from hourly bars** are a rough measure (24 bars a day, not 288).
- **Training starts in 2021** (because of DVOL), so the 2018 bear market and the 2020 COVID crash are not in the training rows.
- **The BTC test was seen in earlier projects** (different models), so it is not a fully virgin holdout.
- **Future improvements:** other coins as a cross-asset test, 5-minute data for jumps, an ordinal model, an HMM regime model, and RL-based switching control.
