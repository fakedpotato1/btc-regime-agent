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

*Pre-registered at the start of phase 3 (2026-12-14), before any backtest was run.*

**Engine:** our own engine in `src/backtest/`, with **futures accounting**: each trade sets a number of units so that exposure = direction × regime multiplier × equity; the units are then held (no hidden rebalancing), P&L = units × price change, and the fee = fee rate × traded notional. `backtesting.py` is used only as a dev/test reference check, not shipped in the app.

**Config:** every run is one **TOML file** (the agent sends the same fields as JSON), validated by a pydantic schema. A result stores its config and a hash of it, so every report can be reproduced exactly.

**Strategies are rules, not code.** A config defines `long_entry`, `long_exit`, `short_entry` and `short_exit` as expressions, e.g. `"rsi(close, 14) < 30 and close > ema(close, 200)"`. The engine parses them with Python's `ast` and allows only a whitelist: `open`, `high`, `low`, `close`, `volume`; `ema`, `sma`, `rsi`, `atr`, `highest`, `lowest`, `macd_line`, `macd_signal`, `macd_hist`, `crosses_above`, `crosses_below`; numbers, comparisons, `and` / `or` / `not`. Anything else is rejected before running. Every building block looks only backwards, so **look-ahead is impossible by construction**, and no user code ever runs. MACD is three single-output functions (defaults 12/26/9): `macd_line(close, 12, 26)` = EMA12 − EMA26, `macd_signal(close, 12, 26, 9)` = EMA9 of the MACD line, `macd_hist(close, 12, 26, 9)` = line − signal. One function per output keeps the grammar free of tuples and attribute access. The menu strategies are ready-made TOML files in `strategies/`, which double as worked examples.

**Exits:** optional `take_profit` and `stop_loss` as a fraction of the entry price (e.g. 0.03 and 0.06). They are checked on **hourly** bars whatever the strategy timeframe and filled at exactly that price. If both are hit in the same hour, the stop loss is assumed first (conservative). After any exit (TP, SL or exit rule) that side stays flat until its entry rule turns false and then true again, so it cannot re-enter instantly. A rule exit or an opposite entry also closes the position; an opposite entry flips it.

| Item | Rule |
|---|---|
| Market | BTCUSDT perpetual futures, **long and short**, position in [−1, +1] × size multiplier (no leverage above 1) |
| Strategies | Ready-made: EMA crossover (default 20/50), Donchian breakout (default 20), buy & hold. Custom: any rule set in the whitelisted language above. |
| Timeframes | 1h, 4h, 1d (4h and 1d resampled from usable hourly bars) |
| Timing | Signal from a bar's close, applied from the next bar. Regime size is set at 00:00 UTC from day t's forecast and held for the next 24 h. |
| Costs | Fee **0.06%** × traded notional (a long→short flip pays twice). **No funding, no slippage** (stated as a limitation). |
| Trade definition | One direction held from entry to exit (rule, TP, SL) or flip. Size changes inside it do not start a new trade. |

**Regime forecasts used:** only out-of-sample predictions: the dev walk-forward predictions (2023-01-01 → 2024-12-24), the fold-4 model's predictions for the 7 embargo days (2024-12-25 → 12-31, still out-of-sample), and the frozen test predictions (2025-01-01 → 2026-11-16). A forecast made at day t's close sizes day t+1, so regime-sized runs start on 2023-01-02. A day with no forecast (the 5 dropped dev days) keeps the previous day's sizing.

**Sizing rules (multiplier on the strategy position):**

| Rule | Multiplier |
|---|---|
| None | 1 |
| A | 0.5 if the hysteresis call is turbulent, else 1 |
| B | 1 − P(turbulent) |
| C | P(calm) + 0.5·P(normal) + 0.25·P(turbulent) |
| D | min(1, target vol ÷ forecast vol). HAR forecast vol = √(365·exp(ŷ)); target = median HAR forecast vol over the dev rows |
| Oracle | Rule A using the realised regime `y`: a perfect-forecast reference, not tradable, labelled as such everywhere (see amendment 1) |

Each rule is also run with the **persistence** baseline in place of HAR (A–C from its transition probabilities; D from the trailing 7-day realised vol), so HAR's added value is visible.

**Selection and judgement (same discipline as phase 2):**
- **Reference strategy:** EMA 20/50 on 1d, long/short.
- **Choose** the HAR sizing rule on **2023-01-02 → 2024-12-24**: highest net Sharpe; ties within 0.05 go to the simplest (A < B < C < D).
- **Judge** it **once** on **2025-01-01 → 2026-11-16**. "Helped" means a higher net Sharpe **and** a smaller max drawdown than the plain strategy, reported with a 30-day circular block bootstrap 95% CI of the daily return-based Sharpe difference. All other rules and strategies are descriptive only.

**Amendment 1 (2026-12-15): trend-friendly sizing rules E-G.** Written *after* seeing the 2023-24 results for rules A-D and the per-regime breakdowns, and before any E-G run or any sized run on 2025-26. It is therefore exploratory, not part of the original pre-registration.

| Rule | Multiplier | Mirror of |
|---|---|---|
| E | 0.5 if the hysteresis call is calm, else 1 | A |
| F | 1 − P(calm) | B |
| G | 0.25·P(calm) + 0.5·P(normal) + P(turbulent) | C |

- **Why:** A-D shrink positions in turbulence, where the trend strategies earned much of their return by *realised* regime. The split by HAR's *predicted* regime is mixed (Donchian did worst in predicted turbulence), so this is a hypothesis to test, not a finding.
- **Choose** one of E-G on the same strategy, window and tie-break as above (E < F < G).
- **C6:** rule A remains the **primary** judgement, unchanged. The E-G winner is run at the same time as a **secondary, exploratory** one with the same "helped" criteria, and is reported as such whatever it shows. No further rules are added before C6.
- **Disclosure:** the plain (unsized) EMA 20/50 and Donchian returns on 2025-26 were viewed on 2026-12-14, before this amendment. No sized run has been made on that period.
- **Naming:** the Oracle is a **perfect-forecast reference for rule A**, not an upper bound: on 2023-24 HAR rule A had a slightly higher Sharpe than it.

**Result (C6, run once on 2026-12-15 from tag `phase3-frozen`): regime sizing did not help.** Plain EMA 20/50: Sharpe 0.48, max drawdown −42.8%. Rule A: 0.31, −41.8% (Sharpe difference −0.17, 95% CI [−0.45, +0.12]). Rule F: 0.28, −32.3% (−0.19, [−0.68, +0.29]). Both reduced the drawdown but lowered the Sharpe, so neither meets the criterion.

- **Correction:** the plain 2025-26 returns viewed on 2026-12-14 came from a script with hidden daily rebalancing (EMA 20/50 about +4%). The correct engine figure is +22.6%, confirmed by `backtesting.py`.
- **Example strategies:** the files in `strategies/` are examples for the app. All five were run on 2025-26 after C6, as descriptive results only.
- **The author's own strategy** is tested once the app is finished. Its rules, TP/SL and timeframe are committed before its first run, the number of earlier versions tried is reported, and any period used to design it is labelled in-sample. It does not change the C6 result.

**Metrics** (gross and net; Sharpe and Sortino with rf = 0, annualised by bars per year): total return, CAGR, volatility, Sharpe, Sortino, Calmar, max drawdown, max and average drawdown duration, exposure, turnover, fees paid, number of trades, win rate, profit factor, expectancy per trade, average holding time. Plus an equity curve against buy & hold with an underwater (drawdown) panel, and a per-predicted-regime breakdown (and the Oracle split).

**Gate:** (1) a hand-calculated 10-bar example matches the engine exactly, including one TP and one SL exit; (2) no look-ahead: changing future prices never changes past positions, for every ready-made strategy; (3) plain EMA 20/50 reconciles with `backtesting.py` on the core stats; (4) forbidden expressions (imports, attribute access, unknown names, `shift`) are rejected.

**Output:** a JSON-ready dict (config, hash, metrics, series). Saving it to MongoDB happens in phase 5.

## 7b. The author's own strategies (phase 3b)

*Written 2026-12-15, before either strategy was run on this project's BTC data. C6 is closed and nothing here changes it.*

**Common setup:** BTCUSDT, 0.06% fee per side, full size, no regime sizing in the headline figure. **Dev** = 2020-06-01 → 2024-12-24. **Out-of-sample window** = 2025-01-01 → 2026-11-16.

**Two ported strategies, parameters unchanged (no tuning here):**

| File | Origin | Status of 2025-26 |
|---|---|---|
| `compression_4h` | 4h, range 44, quiet quantile 0.31, stop 6% (designed on BTC+ETH) | **Already seen.** The author's notes hold BTC-only results to 2026-09-29 (Sharpe 0.82 on the first 70%, 0.52 on the last 30%) |
| `channel_break_60_300` | 1h, channel 60, EMA 300, target 12/6/3%, stop 6% (chosen for ETH) | **Already seen.** 60/300 was picked after the final 30% had been opened, and a near-identical 61/300 test on BTC made about nothing |

Their 2025-26 results are therefore reported as *historical*, never as clean out-of-sample evidence. About 90 other ideas were rejected in the same research programme, so some selection luck is expected.

**Port check:** `channel_break_60_300` run on ETH with the original 0.055% fee gives 820 trades and profit factor 1.173, against 879 and 1.164 in the original Freqtrade run; 718 trades share the same entry hour and side. Known differences: Binance spot instead of Bybit perpetual prices, no funding, and no re-entry until the entry condition has been false once.

**Results (run 2026-12-15):**

| Strategy | Window | Net return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|---|
| Compression 4h | dev 2020-06 → 2024 | +70.4% | 0.65 | −26.0% | 116 |
| Compression 4h | 2025-26 (historical) | +1.3% | 0.12 | −20.4% | 46 |
| Channel 60/300 1h | dev 2020-06 → 2024 | −62.3% (−17.0% before fees) | −0.52 | −63.2% | 655 |
| Channel 60/300 1h | 2025-26 (historical) | −2.6% | 0.07 | −25.7% | 281 |

- **Channel 60/300 was removed from `strategies/`** at the author's decision: it does not transfer from ETH to BTC. It still counts as a strategy tried.
- **Compression stays.** HAR rule A raised its Sharpe and cut its drawdown in both windows (2023-24: 1.36 → 1.45; 2025-26: 0.12 → 0.28), but neither gain is distinguishable from luck (95% CIs [−0.07, +0.28] and [−0.00, +0.34]). Exploratory only, and one of many combinations examined.

### Liquidity sweep reversal (pre-registered 2026-12-15, before any sweep result was computed)

**Idea:** price takes out a recent low, stops are triggered, and price comes back above that low on high volume; go long. The mirror at a recent high is a short. **Prior belief: it will probably fail.** Published tests are mostly negative, no study tests it directly on BTC, and the author's earlier wick version (`FailedExtremeReclaim`, no volume filter) was rejected on 1h and 4h.

**Definition (1h bars, long side; shorts mirror it):**
- level L = lowest low of the N bars ending 4 bars ago, and none of the last 3 bars traded below it (the level is at least 4 hours old and untouched);
- sweep: this bar's low < L − 0.1 × the previous bar's ATR(14);
- reclaim: this bar closes above L;
- volume: this bar's volume ≥ V × the mean volume of the previous 24 bars (V = 0 means no filter);
- enter at the next open. Exits: stop 2%, target 4%, or 24 hours held; an opposite sweep flips. Fee 0.06% per side.

**Step 1, event study (dev only, 2020-06-01 → 2024-12-24):** forward returns over 4, 12 and 24 hours from the next open, in the trade direction. **Primary:** N = 72, V = 1.5, 12 hours. Sweeps are compared with **control bars** that did *not* break the level but had a similar 4-hour move and a similar rejection from the extreme (both in ATR, matched in quintiles). 95% CIs from a bootstrap over calendar weeks. The idea has support only if sweeps beat the controls **and** the mean gross move exceeds the 12 bps round-trip fee.

**Step 2, tuning (dev only), 9 settings and no more:** N ∈ {24, 72, 168} × V ∈ {0, 1.5, 2.5}. Choose the **plateau**, not the peak: the setting with the highest mean Sharpe over itself and its direct grid neighbours, with at least 50 trades. Luck check: a block bootstrap of the *best of nine* Sharpe (10-day blocks).

**Step 3, one run on 2025-01-01 → 2026-11-16** with the chosen setting, whatever steps 1 and 2 say, because the author asked to see it. No re-tuning afterwards.

**Adopt only if** step 1 has support, the dev Sharpe is positive with the best-of-nine p-value < 0.10, **and** the 2025-26 run has a positive net return and profit factor > 1. Otherwise it is recorded as rejected.

**Caveat:** 2025-26 BTC prices have been looked at many times in this project and in the author's earlier research, so even a pass would need confirmation on new data.

**Result (run 2026-12-15): rejected.** Reproduce with `python scripts/liquidity_sweep_dev.py`.

- **Step 1, no support.** Primary test (410 sweeps): mean move over 12 hours −5.6 bps before fees, 95% CI [−26.7, +15.8]; minus matched controls +0.7 bps [−25.7, +27.1]. Sweeps did not reverse more than similar moves that left the level intact.
- **Step 2, all nine settings lost money, before and after fees.** Net Sharpe from −0.34 to −1.14; best-of-nine p = 0.99. Higher volume thresholds lost less in most cases, largely because they traded less. The plateau rule chose N = 168, V = 2.5 (dev: −31.7%, Sharpe −0.64, 130 trades).
- **Step 3, one run on 2025-26:** −5.3% net (+1.8% before fees), Sharpe −0.17, max drawdown −15.0%, 60 trades, profit factor 0.93.

- **Correction (after the run):** the pre-registration says no study tests the idea directly on BTC. That is wrong. Two non-peer-reviewed tests do (Ainora, 15-minute BTC; QF-X), and neither found an edge. See `reports/BTC liquidity sweep reversal evidence.md`. The report's stricter suggestions (15 bp costs, separate sides, 50-100 trades inconclusive) came after the run and would not change the rejection.

Not added to `strategies/`. No further sweep variants are tested on this data.

## 8. App architecture

Streamlit frontend → FastAPI backend (`/predict`, `/ask`, `/agent`) → agent (LangGraph), which has three tools:

1. **Predict:** calls the saved champion model and returns P(regime).
2. **Retrieve:** RAG over risk-management documents plus a **strategy cookbook** (the rule language, indicator explanations, worked TOML examples). The rule grammar itself also sits in the backtest tool's description, so the agent never depends on retrieval to write a valid config. Documents: volatility-regime papers, the Two Sigma article, Binance fee/margin docs and BIS reports, stored in a MongoDB vector index. Answers cite their sources.
3. **Backtest report:** fills a section 7 TOML config (ready-made or custom rules), runs the backtest and saves the report to MongoDB. Validation errors go back to the LLM so it can correct the config. The report (`full_report`) also holds the split by predicted regime, the sizing-rule comparison, small-sample warnings and fixed caveats. The LLM explains these numbers and never computes its own.

The LLM is a hosted API, with keys in env vars. Docker Compose runs the frontend, backend and MongoDB; the images go on Docker Hub.

**Which model the app serves (fixed at the phase 2 freeze, before the test):** the frozen champion, whatever the test says, always shown next to the persistence baseline. If the champion fails the pass rule, the app states plainly that its forecast has not been shown to beat persistence.

## 9. Timeline and gates

| # | Phase | Dates | Output | Gate |
|---|---|---|---|---|
| 0 | Setup | Dec 8 | `.venv`, this plan frozen | Plan approved |
| 1 | Data prep + EDA (2a) | Dec 8–11 | `notebooks/btc_vol_regime.ipynb`, Part A: quality checks, calendar, features, GMM clustering on vol features, regime profiles, label transition matrix, common evaluation set size | Labels persistent and sensible; clusters agree with rule-based labels |
| 2 | Models (2b) | Dec 12–17 | Same notebook, Part B: rungs 0–4 on dev folds → champion → test once → save model | **Hard freeze Dec 17**, results recorded against the pass rule |
| 3 | Backtest tool | Dec 14–18 | `src/backtest/` + config schema; notebook Part C: sizing rule chosen on 2023–24, judged once on 2025–26 | Hand check, no-look-ahead test, reconciles with `backtesting.py` |
| 4 | RAG (2c) | Dec 20–23 | Docs, chunks, embeddings, MongoDB retrieval, ≥5 test questions | Retrieval finds the right passages |
| 5 | Agent + API (2d) | Dec 23–27 | Three tools, FastAPI endpoints | End-to-end demo request works |
| 6 | Frontend + Docker (2e) | Dec 27–30 | Streamlit, Compose, Docker Hub | Starts with one command on a clean machine |
| 7 | Report + video | Dec 30–Jan 3 | PDF report, video ≤10 min | — |

## 10. Known risks and limitations

- **Small sample:** about 1,340 dev days, or about 190 independent weekly blocks. LightGBM may overfit, so logistic regression may tie or win.
- **Turning points:** sudden shocks (LUNA, FTX) give no warning, so the model will be late to flag new turbulence.
- **Jumps from hourly bars** are a rough measure (24 bars a day, not 288).
- **Training starts in 2021** (because of DVOL), so the 2018 bear market and the 2020 COVID crash are not in the training rows.
- **The BTC test was seen in earlier projects** (different models), so it is not a fully virgin holdout.
- **Future improvements:** other coins as a cross-asset test, 5-minute data for jumps, an ordinal model, an HMM regime model, and RL-based switching control.
