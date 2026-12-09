# Blue-chip swing scanner

Every weekday before the US open, GitHub Actions scans the S&P 500 on daily bars and saves
the 3 highest-probability swing setups to `results/latest.json` / `results/latest.md`.
A scheduled Claude task then reads them, checks the news on each stock, and sends a summary.

## How a pick is chosen
1. **Uptrend only:** price above the 200-day average, the 50-day above the 200-day, and the 200-day rising.
2. **One of three setups fires on the last close:**
   - `dip`: 2-day RSI below 10, i.e. a sharp short-term pullback inside the uptrend
   - `reclaim`: close back above the 20-day EMA, 14-day RSI between 40 and 60, MACD histogram rising
   - `breakout`: new 55-day high on at least 1.5x average volume, 14-day RSI below 75
3. **Backtest:** the same rules are run on about 6 years of that stock's history: buy at the next open,
   stop at close minus 2×ATR, target at close plus 3×ATR, exit at the close after 15 days if neither is hit.
4. **Probability:** the stock's own win rate, blended with the setup's win rate across all 500 stocks
   (the blend weights the index-wide rate as 15 trades, which dampens luck in short records).
5. **Filters:** at least $50M average daily dollar volume, no earnings in the next ~15 trading days,
   positive expected return, and at most one pick per sector.

`results/history.csv` records every published pick, and later runs fill in how each one actually
turned out. Use that record, not the backtest numbers, to judge whether the scanner is worth trading.

## Run locally
    pip install -r requirements.txt
    python scanner.py            # live data
    python scanner.py --offline  # simulated prices, for testing the code only

Tuning knobs are at the top of `scanner.py`.

_Not investment advice. Backtested hit rates do not guarantee future results._
