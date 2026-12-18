"""Test candidate LEADING indicators on the same ASX 200 data as backtest_top5.py.
Usage: python backtest_leading.py prices.csv history.csv(XJO) out_dir
Each day (turnover >= $2M), pick the 5 stocks ranked best by each indicator; buy next open;
measure +5/+10/+20 day returns, hit rate, and excess return vs the day's average ASX 200 stock."""
import sys
import numpy as np, pandas as pd
prices_path, xjo_path, out_dir = sys.argv[1:4]
px = pd.read_csv(prices_path, parse_dates=["date"]); px = px[px.code != "XJO"].sort_values(["code", "date"])
px["volume"] = px.volume.astype(float)
H = (5, 10, 20)
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(c, n):
    d = c.diff(); au = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    ad = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean(); return 100 - 100/(1 + au/ad)
fr = []
for code, g in px.groupby("code"):
    g = g.set_index("date")
    if len(g) < 280: continue
    o, c, h, l, v = g.open, g.close, g.high, g.low, g.volume
    ret = c.pct_change()
    e200 = ema(c, 200); up = c > e200
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    bbw = c.rolling(20).std() / c.rolling(20).mean()
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    f = pd.DataFrame(index=g.index)
    f["code"] = code
    f["turnover"] = (c * v).rolling(20).mean()
    f["valid"] = c.rolling(253).count() == 253
    # higher value = more bullish for every indicator below
    f["Momentum 12-1m"] = c.shift(21) / c.shift(252) - 1
    f["Near 52w high"] = c / h.rolling(252).max()
    f["Short-term reversal (1m loser)"] = -(c / c.shift(21) - 1)
    f["Pullback in uptrend (RSI2<10, >200EMA)"] = np.where(up & (rsi(c, 2) < 10), -rsi(c, 2), np.nan)
    f["Volatility squeeze in uptrend"] = np.where(up & (bbw <= bbw.rolling(120).min() * 1.1), -(tr.rolling(10).mean() / tr.rolling(50).mean()), np.nan)
    z = lambda s: (s - s.rolling(60).mean()) / s.rolling(60).std()
    f["OBV up while price flat/down (accumulation)"] = np.where(c / c.shift(20) - 1 <= 0, z(obv.diff(20)), np.nan)
    f["Low volatility (60d)"] = -ret.rolling(60).std()
    f["Momentum 12-1m + 1w pullback"] = np.where(c / c.shift(5) - 1 < -0.03, f["Momentum 12-1m"], np.nan)
    for k in H: f[f"r{k}"] = c.shift(-k) / o.shift(-1) - 1
    fr.append(f)
d = pd.concat(fr).reset_index()
d = d[d.valid & (d.turnover >= 2e6)].copy()
for k in H: d[f"x{k}"] = d[f"r{k}"] - d.groupby("date")[f"r{k}"].transform("mean")
inds = [c for c in d.columns if c not in ("date", "code", "turnover", "valid") and not c[0] in "rx" or c.startswith(("Momentum", "Near", "Short", "Pullback", "Volatility", "OBV", "Low"))]
inds = [c for c in inds if c[0].isupper()]
cur = pd.read_csv(f"{out_dir}/backtest_top5_picks.csv", parse_dates=["date"])[["date", "code"]]
rows = []
def report(name, picks, n_days):
    row = dict(indicator=name, days_with_picks=picks.date.nunique(), of_days=n_days)
    for k in H:
        s = picks[f"r{k}"].dropna(); x = picks[f"x{k}"].dropna()
        row[f"hit{k}"] = round(100 * (s > 0).mean(), 1); row[f"avg{k}"] = round(100 * s.mean(), 2)
        row[f"beat_mkt{k}"] = round(100 * (x > 0).mean(), 1); row[f"excess{k}"] = round(100 * x.mean(), 2)
    # non-overlapping 20d
    days = sorted(picks.dropna(subset=["r20"]).date.unique())
    sel, last = [], None
    for dd in days:
        if last is None or (d.date.drop_duplicates().sort_values().searchsorted(dd) - d.date.drop_duplicates().sort_values().searchsorted(last)) >= 20:
            sel.append(dd); last = dd
    no = picks[picks.date.isin(sel)].groupby("date").x20.mean()
    row["nonoverlap_periods"] = len(no); row["nonoverlap_beat_pct"] = round(100 * (no > 0).mean(), 1)
    rows.append(row)
n_days = d.date.nunique()
report("Baseline: average ASX 200 stock", d, n_days)
report("CURRENT confluence top 5", d.merge(cur, on=["date", "code"]), n_days)
top = {}
for ind in inds:
    p = d.dropna(subset=[ind]).sort_values(["date", ind], ascending=[True, False]).groupby("date").head(5)
    top[ind] = p; report(ind, p, n_days)
# decile spread (whole universe) for continuous indicators
spread = []
for ind in ["Momentum 12-1m", "Near 52w high", "Short-term reversal (1m loser)", "Low volatility (60d)"]:
    q = d.dropna(subset=[ind, "x20"]).copy()
    q["dec"] = q.groupby("date")[ind].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    m = q.groupby("dec").x20.mean() * 100
    spread.append(dict(indicator=ind, top_decile_excess20=round(m.iloc[-1], 2), bottom_decile_excess20=round(m.iloc[0], 2)))
res = pd.DataFrame(rows); res.to_csv(f"{out_dir}/leading_indicators_stats.csv", index=False)
pd.DataFrame(spread).to_csv(f"{out_dir}/leading_indicators_deciles.csv", index=False)
pd.concat([p.assign(indicator=i) for i, p in top.items()])[["date", "indicator", "code"] + [f"r{k}" for k in H]].to_csv(f"{out_dir}/leading_indicators_picks.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.to_string(index=False)); print(pd.DataFrame(spread).to_string(index=False))
