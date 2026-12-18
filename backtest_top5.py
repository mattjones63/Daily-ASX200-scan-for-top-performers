"""Backtest: each trading day, buy the top 5 confluence stocks (project ranking rules)
and measure forward returns at +5/+10/+20 trading days.
Usage: python backtest_top5.py prices.csv [xjo_source.csv] out_dir
Signals are computed only from data up to each day (no look-ahead).
Entry = next day's open (realistic: you see the signal after the close). Also reports close-to-close."""
import sys, json
import numpy as np, pandas as pd

prices_path, xjo_path, out_dir = sys.argv[1:4]
px = pd.read_csv(prices_path, parse_dates=["date"])
xj = pd.read_csv(xjo_path, parse_dates=["date"]); xj = xj[xj.code == "XJO"]
px = px[px.code != "XJO"].sort_values(["code", "date"])
px["volume"] = px["volume"].astype(float)
H = (5, 10, 20)

def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(c, n=14):
    d = c.diff(); au = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    ad = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + au / ad)
def any3(s): return s.astype(float).fillna(0).rolling(3, min_periods=1).max().astype(bool)

frames = []
for code, g in px.groupby("code"):
    g = g.set_index("date").copy()
    if len(g) < 280: continue
    o, c, h, l, v = g.open, g.close, g.high, g.low, g.volume
    e = {n: ema(c, n) for n in (8, 13, 21, 34, 55)}
    ribbon = (e[8] > e[13]) & (e[13] > e[21]) & (e[21] > e[34]) & (e[34] > e[55])
    rising = pd.Series(np.logical_and.reduce([e[n] > e[n].shift() for n in e]), index=g.index)
    s1 = ribbon & rising & (c > e[8])
    # AVWAP anchored at the 52-week (252-bar) low as known on each day
    tp = (h + l + c) / 3; pv = (tp * v).cumsum().values; cv = v.cumsum().values
    lows = l.values; n = len(g); avwap = np.full(n, np.nan)
    for t in range(251, n):
        a = t - 251 + int(np.argmin(lows[t-251:t+1]))
        pv0 = pv[a-1] if a > 0 else 0; cv0 = cv[a-1] if a > 0 else 0
        avwap[t] = (pv[t] - pv0) / (cv[t] - cv0)
    avwap = pd.Series(avwap, index=g.index)
    s2 = c > avwap
    r = rsi(c); s3 = (r >= 50) & (r <= 70) & (r > r.shift())
    macd = ema(c, 12) - ema(c, 26); hist = macd - ema(macd, 9)
    s4 = ((hist > 0) & (hist.shift() <= 0)) | ((hist > hist.shift()) & (hist.shift() > hist.shift(2)))
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    cmf = (mfm.fillna(0) * v).rolling(20).sum() / v.rolling(20).sum()
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    s5 = (cmf > 0.05) & (obv >= obv.rolling(20).max())
    sig = pd.concat([any3(s) for s in (s1, s2, s3, s4, s5)], axis=1)
    score = sig.sum(axis=1)
    volratio = v / v.shift().rolling(20).mean()
    brk = (c > h.shift().rolling(20).max()) & (volratio >= 1.5)
    turnover = (c * v).rolling(20).mean()
    f = pd.DataFrame(dict(code=code, score=score, breakout=brk, vol_ratio=volratio,
                          turnover=turnover, valid=avwap.notna(), close=c))
    for k in H:
        f[f"ret{k}_open"] = c.shift(-k) / o.shift(-1) - 1   # buy next open, hold to close of day t+k
        f[f"ret{k}_close"] = c.shift(-k) / c - 1
    frames.append(f)

d = pd.concat(frames).reset_index()
d = d[d.valid & (d.turnover >= 2e6)]
d = d.sort_values(["date", "score", "breakout", "vol_ratio"], ascending=[True, False, False, False])
d["rank"] = d.groupby("date").cumcount() + 1
universe = d.groupby("date").size()
top5 = d[d["rank"] <= 5]

# XJO regime and forward returns
xc = xj.set_index("date").close.sort_index()
regime = (xc > ema(xc, 200)).rename("bullish")
xret = {k: (xc.shift(-k) / xc - 1) for k in H}

out = {"first_signal_day": str(top5.date.min().date()), "last_signal_day": str(top5.date.max().date()),
       "avg_universe": round(float(universe.mean()), 1)}
rows = []
def stats(label, sub, k, basis):
    col = f"ret{k}_{basis}"; s = sub[col].dropna()
    if not len(s): return
    rows.append(dict(group=label, horizon=f"+{k}d", basis=basis, picks=len(s), days=sub.loc[s.index, "date"].nunique(),
        hit_rate=round(100 * (s > 0).mean(), 1), avg_ret=round(100 * s.mean(), 2), median_ret=round(100 * s.median(), 2),
        win_avg=round(100 * s[s > 0].mean(), 2), loss_avg=round(100 * s[s <= 0].mean(), 2)))
for k in H:
    for basis in ("open", "close"):
        stats("Top 5 picks", top5, k, basis)
        stats("Top 1 pick", d[d["rank"] == 1], k, basis)
        stats("Score 5", d[d.score == 5], k, basis)
        stats("Score 4", d[d.score == 4], k, basis)
        stats("Score 0-2", d[d.score <= 2], k, basis)
        stats("All screened stocks (baseline)", d, k, basis)
        b = top5.merge(regime, left_on="date", right_index=True, how="left")
        stats("Top 5, XJO Bullish", b[b.bullish == True], k, basis)
        stats("Top 5, XJO Caution", b[b.bullish == False], k, basis)
res = pd.DataFrame(rows)

# Portfolio view: equal-weight basket of the day's top 5 vs XJO; "one or more up" rate
port = []
for k in H:
    col = f"ret{k}_open"
    g = top5.dropna(subset=[col]).groupby("date")[col]
    basket = g.mean(); anyup = g.apply(lambda s: (s > 0).any()); n_up = g.apply(lambda s: (s > 0).sum())
    xr = xret[k].reindex(basket.index)
    m = xr.notna()
    port.append(dict(horizon=f"+{k}d", days=len(basket),
        basket_up_pct=round(100 * (basket > 0).mean(), 1), basket_avg=round(100 * basket.mean(), 2),
        at_least_one_up_pct=round(100 * anyup.mean(), 1), avg_winners_of_5=round(n_up.mean(), 2),
        xjo_up_pct=round(100 * (xr[m] > 0).mean(), 1), xjo_avg=round(100 * xr[m].mean(), 2),
        beat_xjo_pct=round(100 * (basket[m] > xr[m]).mean(), 1)))
port = pd.DataFrame(port)

# Non-overlapping test: buy top 5 every 20th trading day (independent samples)
days = sorted(top5.dropna(subset=["ret20_open"]).date.unique())[::20]
no = top5[top5.date.isin(days)].groupby("date").ret20_open.mean()
out["non_overlap_20d"] = dict(periods=len(no), up_pct=round(100*(no > 0).mean(), 1),
    avg=round(100*no.mean(), 2), compounded=round(100*((1+no).prod()-1), 1),
    by_period={str(k.date()): round(100*v, 1) for k, v in no.items()})

res.to_csv(f"{out_dir}/backtest_stats.csv", index=False)
port.to_csv(f"{out_dir}/backtest_basket.csv", index=False)
top5.to_csv(f"{out_dir}/backtest_top5_picks.csv", index=False)
json.dump(out, open(f"{out_dir}/backtest_summary.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(json.dumps(out, indent=1)); print(res[res.basis == "open"].to_string(index=False)); print(port.to_string(index=False))
print(res[res.basis == "close"][["group","horizon","hit_rate","avg_ret"]].to_string(index=False))
