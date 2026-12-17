# Summary: Single-Asset Adaptive Leveraged Volatility Control (2026)

*Our own summary of Devanathan and co-authors at BlackRock (2026), arXiv 2603.01298. Page numbers refer to the original PDF.*

## What the paper is about
Volatility targeting means adjusting the size of a holding so that the risk of the whole portfolio stays near a chosen level. The paper proposes a more accurate way to do this for one risky asset plus cash (pp. 1-2).

## The standard method
The usual rule sets the size to target volatility divided by estimated volatility, with an upper limit on leverage (p. 5). It is simple, but estimates from past returns arrive late, so the rule lags when volatility changes suddenly (p. 2). The authors list its known problems: frequent trading, sudden jumps in leverage and sensitivity to the estimate (p. 2).

## The proposed improvement
The new method also looks at the volatility that the portfolio actually had. If it was above the target, the next position is made smaller, and if it was below, larger (p. 6). It needs only four settings (p. 5).

## Results
On a fund tracking the S&P 500 from 2000 to 2024, with a 15% target, the average miss from the target fell from 2.3 percentage points with the standard method to 0.4 with the new one. The worst loss was 38.6% and 37.1%, against 55.3% for simply holding the fund (p. 9). Tests on 44 funds from 2010 to 2024 gave similar accuracy (pp. 10-11).

## The cost
More accurate control needs much more trading. Turnover was roughly 800% to 1,800% with the new method, against 70% to 100% with the standard one. The authors say the standard method may be better where trading is expensive (pp. 10-11).

## Limits
The goal was steady risk, not higher profit. The tests used funds that had risen by more than 5% a year (p. 10), and did not include bitcoin, which trades all day and moves more sharply. The comment about bitcoin is our own.
