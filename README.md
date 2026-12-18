# Daily ASX 200 scan

- `fetch_history.py constituents.csv history.csv` : 2 years of daily bars (Yahoo, ".AX") plus XJO.
- `pullback_screen.py history.csv constituents.csv out_dir` : daily pullback-in-uptrend screen
  (close > 200 EMA, 12-1 month momentum > 0, RSI(2) < 10 = buy signal; RSI(2) 10-25 = watch).
  Add `--backtest` to re-check the rule on the same history.
- `confluence_screen.py` : the original five-signal Institutional Confluence screen.
- `backtest_top5.py`, `backtest_leading.py` : backtests behind the switch to pullbacks.

Not financial advice.
