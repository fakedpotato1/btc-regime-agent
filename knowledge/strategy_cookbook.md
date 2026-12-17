# Strategy cookbook: strategy types, exits and sizing in plain English

This guide explains ideas that can be tested in the app's backtest. It does not recommend any of them. The strategy types are only examples: any combination of the building blocks below can be tested.

## Indicators you can use
Every indicator uses only the current bar and earlier ones. `n` is a number of bars from 1 to 1000.

| Building block | Meaning |
|---|---|
| `open`, `high`, `low`, `close`, `volume` | The current bar's prices and traded volume |
| `sma(x, n)` | Simple moving average |
| `ema(x, n)` | Exponential moving average, which reacts faster to recent prices |
| `rsi(x, n)` | Relative strength index, 0 to 100. High means mostly rising lately, low mostly falling |
| `macd_line(x, fast, slow)` | Fast EMA minus slow EMA |
| `macd_signal(x, fast, slow, signal)` | EMA of the MACD line |
| `macd_hist(x, fast, slow, signal)` | MACD line minus its signal line |
| `true_range()` | Size of the current bar, including any gap from the previous close |
| `atr(n)` | Average true range: the typical bar size |
| `highest(x, n)`, `lowest(x, n)` | Highest or lowest value of the last n bars, including the current one |
| `quantile(x, n, q)` | Value that a share q of the last n bars lies below, for example q = 0.2 for the lowest fifth |
| `prev(x, k)` | The value k bars ago |
| `larger(a, b)`, `smaller(a, b)` | The larger or smaller of two values |
| `crosses_above(a, b)`, `crosses_below(a, b)` | True on the bar where a moves above or below b |

`x` can be a price, another indicator or a calculation, so `sma(volume, 20)` and `ema(high - low, 10)` both work.

## How to combine indicators into rules
A strategy has up to four rules: long entry, long exit, short entry and short exit. Each rule must be true or false. Conditions are joined with `and`, `or` and `not`, compared with `<`, `<=`, `>` and `>=`, and values can be added, subtracted, multiplied and divided. Without an exit rule, a trade ends when the opposite entry, a take profit, a stop loss or a time limit closes it.

Examples of entry and exit rules, shown for illustration and not tested for profit:
- Trend with a momentum filter: `ema(close, 20) > ema(close, 50) and rsi(close, 14) < 70`
- Breakout with rising volume: `close > prev(highest(high, 20), 1) and volume > 1.5 * sma(volume, 20)`
- Dip in an uptrend: `close > sma(close, 200) and rsi(close, 14) < 30`
- Exit that trails the recent high: `close < prev(highest(high, 20), 1) - 3 * atr(14)`

For a breakout, use `prev(highest(high, 20), 1)`. Without `prev`, the current bar is part of its own range and the price can never close above it.

## Settings you can change
- **Bar size:** 1 hour, 4 hours or 1 day.
- **Direction:** long and short, long only or short only.
- **Exits:** take profit, stop loss, a take profit that shrinks with time, and a maximum holding time. Percentages are measured from the entry price.
- **Position sizing:** none, or one of the regime sizing rules A to G.
- **Dates:** April 2020 to November 2026. Regime sizing needs January 2023 or later, because that is where genuine out-of-sample forecasts start.
- **Fee:** 0.06% on every buy and every sell unless changed.

## What cannot be tested yet
The app cannot test other coins, several bar sizes in one strategy, partial exits, adding to an open position, or rules based on news, order books, funding rates or open interest. Standard deviation and ready-made Bollinger Bands are not available. If an idea needs one of these, say so and do not replace it with something else without telling the user.

## Trend following with moving averages
A moving average smooths the price. When a fast average is above a slow one, the trend is called up, and the strategy holds a long position; when it is below, the strategy goes short or stays out. It tends to do well in long, steady moves. Its weakness is a sideways market, where the averages keep crossing and each false signal costs a small loss and fees.

## Breakout strategies
A breakout strategy enters when the price closes beyond its recent range, for example above the highest price of the past 20 days. The idea is that leaving a range can start a new move. Many breakouts fail and fall back into the range, so a typical result is many small losses and a few large gains.

## Volatility compression
Quiet periods are often followed by active ones. A compression strategy waits until recent price ranges are unusually small and then trades the first strong move out of the range. The quiet period says that a move may come, not which way it will go.

## Mean reversion
Mean reversion bets that a stretched price will return towards its average. It often wins small amounts frequently, and can lose a lot when a strong trend keeps going. It is close to the opposite of trend following.

## MACD signals
MACD is the gap between a fast and a slow moving average. A signal line, which is an average of that gap, shows when momentum is turning. Crossing above the signal line is read as upward momentum. Like other average-based signals, it reacts late and struggles in sideways markets.

## Take profit and stop loss
A take profit closes a trade after a chosen gain, and a stop loss closes it after a chosen loss. They shape the result together. A small target with a wide stop wins often, but one loss can cancel several wins. A tight stop limits each loss, but normal price noise can trigger it. In a turbulent week, the same percentage stop is more likely to be hit by noise than in a calm one.

## What regime sizing means
Regime sizing changes how large a position is, based on the volatility forecast. It does not change when to buy or sell. Examples in the app:
- **Half size in turbulence:** trade half the normal size while the smoothed forecast says turbulent.
- **Gradual sizing:** the higher the turbulent probability, the smaller the position.
- **Volatility target:** shrink the position when forecast volatility is above a chosen level.
- **Smaller in calm:** the reverse idea, for strategies that need movement to make money.

## Does regime sizing work?
The effect depended on the strategy. In our main test, on an EMA 20/50 trend strategy in 2025-26, halving the size in turbulence gave a lower Sharpe ratio (0.31 against 0.48) and almost the same worst loss (-41.8% against -42.8%). On a volatility compression strategy the same rule gave a slightly higher Sharpe ratio (0.28 against 0.12). Neither difference was large enough to rule out luck. Test it on your own strategy instead of assuming that it helps.

## Why the effect differs between strategies
Reducing size in turbulent weeks reduces losses, but it also reduces gains. A trend strategy may earn much of its profit in the same large moves that make a week turbulent, so smaller positions can remove its best trades. A strategy that mostly loses in wild markets has more to gain from trading smaller.

## How the backtest works
Signals are read when a bar closes and traded from the next hour, so the strategy never uses future prices. Positions are long, short or flat, at no more than 1 times the account value. A fee of 0.06% is charged on every trade by default. If a take profit and a stop loss could both have been hit in the same hour, the loss is assumed to come first.

## What the backtest leaves out
Funding payments, slippage, leverage above 1 times and forced liquidation are not modelled. Real results would usually be worse, especially for strategies that trade often or hold positions for a long time.

## How to read a backtest result
- **Sharpe ratio:** return compared with how bumpy the ride was. Higher is better.
- **Maximum drawdown:** the largest fall from a peak. Ask whether you could have stayed in through it.
- **Number of trades:** with few trades, a result says little.
- **Buy and hold:** if simply holding Bitcoin did better with less risk, the strategy added nothing.
- **Tries:** the more versions you test, the more likely it is that the best one was lucky.
