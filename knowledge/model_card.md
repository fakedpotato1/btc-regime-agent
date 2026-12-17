# Model card: BTC 7-day volatility regime forecast (HAR)

## What the model predicts
The model forecasts how much Bitcoin's price is likely to move over the next 7 days. It gives three probabilities that add up to 100%: calm, normal and turbulent. It does not predict whether the price will go up or down. The forecast covers BTCUSDT only and is updated once a day, after the UTC day has ended.

## What calm, normal and turbulent mean
The regimes are relative to the past year. The 7-day volatility is compared with all the 7-day periods of the trailing 365 days. The lowest third is calm, the middle third is normal and the highest third is turbulent. So "calm" means calm for Bitcoin in the past year, not calm compared with shares or bonds.

## Does HAR beat the simple baseline?
The baseline is persistence: it assumes that next week will resemble this week. HAR has not been shown to beat persistence. In the one-time test on 2025-01-01 to 2026-11-16 their probability scores were practically tied: log loss 0.950 for HAR and 0.945 for persistence, where lower is better. The 95% confidence interval of the difference, -0.071 to +0.086, includes zero. For this reason the app always shows the two forecasts side by side.

## How well does HAR catch turbulent weeks?
In the 2025-26 test, HAR's most likely regime caught 136 of 178 turbulent weeks (76%). Persistence caught 84 (47%). HAR also raised more false alarms: when it said turbulent it was right 46% of the time, against 49% for persistence. In short, HAR misses fewer turbulent weeks, but more than half of its turbulent warnings were wrong. The weeks are counted daily and overlap, so these are not 178 independent events.

## When should I not rely on the forecast?
- **Sudden shocks.** An exchange failure or surprise news gives no warning in past prices, so the model reacts only afterwards.
- **After volatility has fallen for a long time.** HAR leans towards the higher volatility of its training years and can predict turbulence too often.
- **For the normal regime.** HAR rarely names normal as the most likely regime, so treat that class with extra care.
- **For direction, other coins, or periods other than 7 days.** The model was not built or tested for them.

## How to read a forecast
Read the probabilities, not only the headline. A turbulent probability of 45% and one of 90% can give the same headline but are very different messages. The headline can change from one day to the next: in the test it changed about 1.5 times a week. When HAR and persistence disagree strongly, treat the outlook as uncertain.
