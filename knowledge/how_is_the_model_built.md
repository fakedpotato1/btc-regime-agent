# How is the model built: process, choices and assumptions

## The goal and why we chose volatility
Studies have found that volatility is sticky and partly predictable: large moves tend to follow large moves. Andersen and Bollerslev (1998) showed that standard models can forecast the volatility of financial returns well. For Bitcoin, Bariviera (2017) found long memory in daily volatility throughout 2011 to 2017, while daily returns after 2014 looked like random noise. We therefore predict the volatility regime of the next 7 days, not the price.

## Data used and how it was cleaned
The target and the HAR inputs come from hourly BTCUSDT prices on Binance, in UTC. Only complete hours with at least one trade are used. A day with fewer than 20 usable hours is treated as missing, so that an exchange outage does not look like a calm day. Gaps are reported and never filled in. For the other candidate models we also used Deribit's implied volatility index (DVOL), funding rates, open interest and the calendar of US central bank meetings. Open interest rows equal to zero were removed as errors.

## How volatility is measured
Daily realised variance is 24 times the average squared hourly return. Averaging hourly moves gives a steadier measure than one daily price change. The weekly figure is the average over 7 days.

## The models we compared
- **No-skill reference:** one third for each regime.
- **Persistence:** how often each regime followed the current one in the past.
- **HAR:** a linear regression on the volatility of the last day, week and month.
- **Logistic regression:** one version with price features only and one with all 14 features.
- **LightGBM:** a tree-based machine learning model with all 14 features.

## Why HAR was chosen
The selection rule was written before any model was run: the lowest average log loss over four validation periods in 2023 and 2024. HAR scored 1.036, persistence 1.062, LightGBM 1.066 and the logistic models 1.079 and 1.093. HAR is also easy to explain, because it has only four coefficients and one error term.

## How we avoided looking into the future
- Every input is known at the end of the day on which the forecast is made.
- The models were always trained on the past and checked on a later period.
- A 7-day gap separates training from checking, because each target looks 7 days ahead.
- All choices used data up to December 2024. The 2025-26 test was run once, after everything was fixed.

## How a volatility forecast becomes three probabilities
HAR predicts one number: the log of next week's variance. Past errors show how far such predictions usually miss. Placing a bell curve of that width around the prediction gives the chance of landing below the calm cut-off, above the turbulent cut-off, or in between.

## Assumptions behind the model
- **The past year is a fair yardstick.** Cut-offs come from the trailing 365 days, so the meaning of turbulent shifts slowly over time.
- **Errors follow a bell curve on the log scale, with a constant width.** Real markets produce more extreme surprises than that.
- **The relationship learned in April 2021 to December 2024 still holds.** The coefficients are not updated.
- **Hourly prices on one exchange represent the Bitcoin market.**

## What did not go as hoped
- HAR's lead over persistence in 2023-24 did not carry over to the 2025-26 test.
- The logistic and LightGBM models did worse than persistence in 2023-24 and better in 2025-26 (log loss 0.91 to 0.92). We did not switch to them, because choosing a model after seeing its test score makes the score look better than it really is.
- Model rankings changed between periods, so no model was reliably best.

## Changes made after the test
The app's headline was first a smoothed call, which warned above a 60% turbulent probability and stopped below 40%. After the test we changed it to the most likely regime, because smoothing missed many turbulent weeks. The 2025-26 results were known by then and were used in that decision. The model and its probabilities did not change.

## Limits of the evidence
There are about 190 independent weeks of development data, which is few. The training data starts in 2021, so it does not include the 2018 bear market or the March 2020 crash. The 2025-26 test period was not completely unseen, because its prices were already known when the model was designed.

## What we would try next
Ideas for later are measuring volatility relative to its own recent level, updating the model regularly, better-calibrated probabilities, finer price data for sudden jumps, and testing on other coins.

## References
- Andersen, T. G. and Bollerslev, T. (1998). Answering the Skeptics: Yes, Standard Volatility Models Do Provide Accurate Forecasts. International Economic Review, 39(4), 885-905.
- Bariviera, A. F. (2017). The inefficiency of Bitcoin revisited: a dynamic approach. Economics Letters. https://doi.org/10.1016/j.econlet.2017.09.013
