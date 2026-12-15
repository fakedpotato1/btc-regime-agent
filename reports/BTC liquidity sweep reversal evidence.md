# BTC liquidity sweeps rarely beat costs

> **Status note, 2026-12-15.** This report was written without knowing that the pre-registered test had already been run. The sweep strategy was **rejected**: sweeps did not beat matched controls, all nine settings lost money on 2020-24 even before fees, and the single 2025-26 run returned -5.3%. Full result: `docs/PLAN.md`, section 7b. The suggested amendments below were therefore not applied; they are stricter than the test used and would not change the outcome.

**No credible evidence was found that an hourly BTC sweep reversal is tradable after costs, and the most transparent direct tests are negative.** A 15-minute BTC test of 7,479 sweeps reached its 2R target in 25.3% of ended trades, against the 33.3% needed to break even before costs. A separate BTC study found no demonstrated edge over random entries with the same hour and stop. The best supporting evidence concerns something broader: large 1-4 hour BTC moves partly reversed in 2015-2018, before fees. Nobody has shown that taking out a prior high or low adds anything to that effect. Volume is no rescue, because theory, trading lore and crypto data disagree on its sign. The sensible prior is "no edge", and the first question to test is whether sweeps beat equally large moves that did not sweep a level. If they do not, tuning should stop. The pre-registration already in `docs/PLAN.md` asks this question, and its design is mostly sound. Its main gaps are slippage, the assumed direction of the volume filter, and the lack of any unseen BTC data.

**How sources were read.** Each citation carries a tag:

| Tag | Meaning |
|---|---|
| **[full]** | The relevant sections of the paper were read |
| **[page]** | A web page was read through an extraction tool, not checked line by line |
| **[abstract]** | Only the abstract or landing page was seen |
| **[snippet]** | Only a search excerpt was seen; treat it as a lead |
| **[calc]** | Arithmetic done for this research, not a source's claim |

## Stops cluster near levels, but crossing them extends moves

The sweep story has a real foundation, though it points the other way. Order records from one large currency-dealing bank in 1999-2000 show stop-loss orders sitting just beyond round numbers and take-profit orders sitting on them ([Osler, SR 125](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf)) [full]. Touching a level therefore favours a bounce, while crossing it triggers stops. Osler concludes that stops "propagate trends" and contribute to price cascades. **After a cross, the extra 15-minute move was only 0.3-0.9 basis points (bp)**, and effects lasted hours, not days ([Osler, SR 150](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr150.pdf)) [full].

Two limits matter. This is currency data on round numbers, and no source was found showing where BTC stops actually sit. In BTC itself, prices cluster at round numbers but show no significant return pattern afterwards ([Urquhart 2017](https://ideas.repec.org/a/eee/ecolet/v159y2017icp145-148.html)) [abstract]. A reversal after a true break needs a further ingredient, such as forced selling running out, and that step is undocumented.

The strongest pro-reversal evidence is De Nicola's study of Bitstamp BTC from March 2015 to June 2018. Fading the last bar and holding for one bar earned more as the move grew ([De Nicola 2021](https://ledger.pitt.edu/ojs/ledger/article/download/213/212/1232)) [full]:

| Bar | All moves | Over 2 SD | Over 3 SD | Over 4 SD |
|---|---|---|---|---|
| 1h, gross per trade | 0.03% | 0.15% | 0.21% | 0.34% |
| 2h, gross per trade | 0.05% | 0.30% | 0.49% | 0.74% |

The same study found no daily autocorrelation (-0.007, p = 0.80), so any bounce belongs to a window of hours. A second paper reports overreaction after negative hourly shocks, most important 6-24 hours later ([Miralles-Quiros 2022](https://ideas.repec.org/a/taf/recsxx/v25y2022i1p1294-1313.html)) [abstract].

**More recent evidence is much less encouraging.** A 2016-2025 study of hourly BTC found session reversal contrasts of about 24-28 bp, yet a one-way break-even cost of only about 2.1 bp, and no rule survived its data-snooping test ([MDPI JRFM 2026](https://www.mdpi.com/1911-8074/19/9/692)) [page]. At daily horizons the evidence tilts towards continuation. BTC kept rising after 10-50 day highs and bounced from lows, although that test reports no costs or out-of-sample check ([Quantpedia](https://quantpedia.com/trend-following-and-mean-reversion-in-bitcoin/)) [page]. Donchian breakout portfolios of liquid coins report a net Sharpe above 1.5 ([Zarattini et al. 2025](https://ideas.repec.org/p/chf/rpseri/rp2580.html)) [abstract]; that is a multi-coin result, not an hourly BTC one.

## Transparent tests lose while profitable ones fail arithmetic checks

Direct tests exist, but none found is peer-reviewed. They split cleanly by quality.

| Test | Data | Result | Costs | Weight |
|---|---|---|---|---|
| [Ainora, sweep](https://ainoratrading.com/learn/ict/liquidity-sweep/) [page] | BTC 15m, 2024 to Feb 2026 | 7,479 sweeps; 25.3% hit 2R; about -0.24R [calc] | $20 spread only | Moderate |
| [Ainora, Turtle Soup](https://ainoratrading.com/learn/ict/turtle-soup/) [page] | Same | 3,157 setups; 28.4% hit 2R; about -0.15R [calc] | $20 spread only | Moderate |
| [QF-X](https://github.com/911duplessis/QF-X-foundation/pull/4) [page] | BTCUSD, out of sample | Long -13.87 bp against -2.18 for random timing (p = 0.878); short -1.71 against -9.90 (p = 0.086) | Half spread plus slippage, values not given | Moderate |
| [Spring/upthrust](https://www.mql5.com/en/blogs/post/782618) [page] | Gold, 324 variants, checked 2018-26 | Median -0.07R; best 4h variant fell from +0.23R to -0.27R | Real spread | Moderate, not BTC |
| [Thrive](https://thrive.fi/blog/trading/swing-failure-patterns) [page] | BTC, ETH, SOL, alts | Claims 68% wins, profit factor 1.92 | Undisclosed | Very low |
| [Backtrex](https://backtrex.com/en/blog/liquidity-sweep-strategy-backtest-results) [page] | EURUSD, gold 1h | Claims profit factor 1.68 | Undisclosed | Very low |

The two positive headlines do not survive basic checks. Thrive's own average win, average loss and win rate imply a profit factor near 4.5, not the roughly 1.9 it states [calc]. Backtrex's yearly trade counts do not match its in-sample and out-of-sample split [calc]. Two unreviewed preprints add to the doubt. One found no pattern beat matched random entries on the S&P 500 ([Tangirala](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7483658)) [snippet]. The other found that currency sweep rules mostly favoured continuation ([Mahadzva](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7430998)) [snippet].

Scoring explains much of the pattern's reputation. In one study of modelled liquidation clusters, **wick sweeps "reversed" 67% of the time, but random levels scored 68%**, and the win rate measured as a trade from the close was 48% ([dev.to study](https://dev.to/deanding/how-to-read-a-liquidation-heatmap-and-what-23347-backtested-cluster-sweeps-say-about-trading-it-3l65)) [page]. Ending on the original side of a level is not profit.

These negatives are not proof of absence. Ainora's stops sat exactly at the wick tip, where costs bite hardest, and QF-X's timeframe and dates were not visible. Losing on the reversal also does not prove that the opposite trade wins.

## A closed-bar definition removes most hidden look-ahead

Every version of the pattern shares one core: price trades beyond a prior extreme, then fails to hold there. They differ on how far back to look, how old the level must be, how deep the break may go, and how long the reclaim may take. Turtle Soup uses a 20-bar extreme at least three or four bars old, and sources disagree on which ([ProEA](https://proea.app/en/blog/turtle-soup)) [page]. The gold test capped the break at 0.5 or 1 average true range (ATR) ([MQL5](https://www.mql5.com/en/blogs/post/782618)) [page]. No source validates a depth for hourly BTC.

A clean hourly rule for the long side is below, and shorts mirror it. It is a synthesis, not a published strategy, and follows the definition already pre-registered in `docs/PLAN.md`.

```
At the close of bar t:
level   = lowest low of the N bars ending at t-4
fresh   = none of bars t-3 .. t-1 traded below level
sweep   = low[t] < level - 0.1 * ATR14[t-1]
reclaim = close[t] > level
rvol    = volume[t] / mean(volume[t-24 .. t-1])
signal  = fresh and sweep and reclaim   (and rvol >= V, if a filter is used)
entry   = open[t+1] plus costs
exit    = stop, target or time limit; if stop and target share a bar, count the stop first
```

Rolling extremes are safer than swing pivots, because a pivot is only known several bars later. Requiring the close back inside avoids guessing the order of events within a bar. Next-open entry matters especially with a volume filter, since volume is unknown until the bar closes. In one index breakout test, filling at the old level after a volume trigger turned **-0.11R into a false +0.90R** ([MQL5](https://www.mql5.com/en/blogs/post/776238)) [page]. Lookback is also a hypothesis in its own right: 20 daily bars equal 480 hourly bars, not 20.

Costs then shape the stop. Binance's standard taker fee was 5 bp per side over 2021-2024 ([Kim and Hansen 2026](https://arxiv.org/pdf/2607.09426)) [full], and BTC spreads are normally tiny but reached 5.95 bp on 12 March 2020 ([He et al.](https://arxiv.org/pdf/2212.06888)) [full]. A reasonable plan is **12-15 bp per round trip, stressed at 20-25 bp**; the slippage part is an assumption. At 14 bp, a 0.5% stop loses 0.28R per trade to costs, while a 2% stop loses 0.07R [calc]. The planned 2% stop and 4% target therefore need about 36% wins among trades that reach either exit [calc]. The trade-off is that a fixed 2% stop no longer marks the point where the sweep idea is wrong.

## Move size and side deserve testing before volume

No filter has been validated on BTC sweeps. The ranking below is a judgement based on neighbouring evidence.

| Priority | Filter | Expected direction | Why |
|---|---|---|---|
| 1 | Move size divided by recent volatility | Larger means stronger reversal | BTC hourly evidence, but 2015-18 and before fees |
| 2 | Side and daily trend | Swept lows bounce; highs in an uptrend continue | BTC daily evidence, no costs shown |
| 3 | Relative volume | Two-sided | Sources conflict |
| 4 | Open-interest change | Falling means forced flow is ending | Plausible mechanism, no return test found |
| Controls | Volatility regime, funding, hour or weekend | No firm sign | Weak or overlapping evidence |

Volume deserves the most caution because it is the popular ingredient. In US stocks, falls on high volume were more likely to be followed by higher expected returns ([Campbell et al. 1993](https://ideas.repec.org/a/oup/qjecon/v108y1993i4p905-939..html)) [abstract]. Across crypto pairs the result flips. Value-weighted daily reversal was significant after low volume, while **high-volume reversal lost 0.69% per day after costs** ([Riksbank WP 413](https://www.riksbank.se/globalassets/media/rapporter/working-papers/2022/no.-413-trading-volume-and-liquidity-provision-in-cryptocurreny-markets.pdf)) [full]. That is a daily comparison across coins, so it does not settle an intraday BTC question. The gold spring test found both low- and high-volume filters slightly worse than none ([MQL5](https://www.mql5.com/en/blogs/post/782618)) [page].

Relative volume should also be compared with the same hour or hour of week. Weekend volume ran about 20% below the weekly mean in the 2015-18 BTC sample ([De Nicola 2021](https://ledger.pitt.edu/ojs/ledger/article/download/213/212/1232)) [full], so a plain 24-bar average partly measures the clock.

Open interest is the most original test available, since no study was found reporting BTC returns after sweeps split by its change. It fell 24.6% intraday in the October 2025 cascade, so it does mark forced deleveraging ([arXiv 2607.27070](https://arxiv.org/pdf/2607.27070)) [full]. It should be measured in BTC units and lagged to its publication time.

## Test the event first, then tune nine settings

Small samples, more than fees, limit what can be learned. With a 2% standard deviation per trade, **100 trades need a net mean of about 33 bp just to reach one-sided 5% significance with a single trial** [calc]. Trying more settings raises the bar. With five years of data, testing more than 45 independent configurations almost guarantees one with an in-sample Sharpe of 1 and an expected out-of-sample Sharpe of 0 ([Bailey et al.](https://www.davidhbailey.com/dhbpapers/backtest-pseudo.pdf)) [full].

| Independent settings tried | Per-trade Sharpe needed, 100 trades | 300 trades |
|---|---|---|
| 1 | 0.16 | 0.09 |
| 10 | 0.32 | 0.19 |
| 20 | 0.36 | 0.21 |

*[calc]: approximate hurdle for 95% confidence, assuming independent trades and normal returns. Fat tails raise it.*

The order of work follows from this. First, measure forward returns for every unfiltered sweep and compare them with matched non-sweep bars of similar move size, volatility and rejection. Also measure breaks that closed beyond the level, because the cascade evidence predicts continuation there. Report longs and shorts separately so BTC's upward drift cannot pose as skill. Second, test filters across all events rather than on a shrinking set of trades. Third, tune a small grid and choose a plateau, averaging each cell with its neighbours. Plateaus help but guarantee nothing: one BTC study that used this method still saw its top training choice underperform its second choice out of sample ([Mroziewicz and Slepaczuk 2026](https://arxiv.org/pdf/2602.10785v1)) [full].

Then correct for the search. A block bootstrap of the best of all settings suits this sample size, supported by a deflated Sharpe ratio, which adjusts for the number of trials, sample length and fat tails ([Bailey and Lopez de Prado](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)) [full]. Cross-validation estimates of overfitting are a secondary diagnostic with so few trades. Finish with vetoes that cannot become new tuning choices: 25 bp costs, one-bar-late entry, removal of the best five trades, and results by year and side.

**The existing pre-registration already does most of this.** It has a matched-control event study, nine settings, plateau selection, a best-of-nine bootstrap and one later run. Five points deserve a dated amendment before any result is computed:

| Current plan | Suggested amendment |
|---|---|
| Says no study tests the idea directly on BTC | Correct this: Ainora and QF-X do, though neither is peer-reviewed |
| Primary volume setting is V = 1.5 | Keep it, but report V = 0 beside it and state that the high-volume direction is contested |
| Hurdle is the 12 bp fee, with no slippage | Require the lower confidence bound above zero after 15 bp, and show 25 bp |
| Does not say longs and shorts are reported apart | Report each side separately, as description only |
| Minimum of 50 trades | Treat 50-100 trades as inconclusive rather than a pass |

Move size should stay a matching variable in this round. Adding it, trend or open interest as extra filters would enlarge the search, so each belongs in a separate, later pre-registration.

The final run on 2025-26 cannot be called clean, because `docs/PLAN.md` records that those prices have been viewed many times. Real confirmation needs forward paper trading with frozen rules, or coins not yet examined, with simultaneous signals counted as one event. Even then power is limited: at 100 trades and a true per-trade Sharpe of 0.15, the chance of detecting the edge is about 44% [calc]. "Inconclusive" must be an allowed verdict.

## Conclusion

The useful question is not whether swept levels bounce, since random levels do that just as often. It is whether the level carries information beyond the size of the move. That makes the event study the real experiment and the strategy backtest a follow-up. If sweeps match their controls, the honest reading is that any bounce is generic short-term overreaction, and the next project should study large moves directly.

A failure would still be informative, because neither the sweep label nor the open-interest story appears to have had a careful public test on hourly BTC. The result most worth distrusting is a good one that depends on high volume, long trades only, or a single grid cell. Evidence that would change this view is a sweep effect that beats matched controls on both sides, survives 25 bp, and repeats on data nobody has yet seen.
