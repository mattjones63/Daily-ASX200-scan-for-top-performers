"""ASX 200 Institutional Confluence screen (project spec), run on a stored OHLCV file.
Usage: python confluence_screen.py prices.csv constituents.csv out_dir
prices.csv columns: date,code,open,high,low,close,volume
"""
import sys, json
import numpy as np, pandas as pd

prices_path, cons_path, out_dir = sys.argv[1:4]
px = pd.read_csv(prices_path, parse_dates=["date"]).sort_values(["code", "date"])
px["volume"] = px["volume"].astype(float)
cons = pd.read_csv(cons_path, dtype=str)
names = dict(zip(cons.code, cons.company))
asof = px.date.max()

# Old browser-built store had ZIP's 5-for-1 consolidation (2026-11-20) unadjusted; Yahoo data is already adjusted.
z = px[(px.code == "ZIP")].set_index("date").close
if len(z[z.index < "2026-11-20"]) and z[z.index < "2026-11-20"].iloc[-1] < 3:
    m = (px.code == "ZIP") & (px.date < "2026-11-20")
    px.loc[m, ["open", "high", "low", "close"]] *= 5
    px.loc[m, "volume"] /= 5
xjo = px[px.code == "XJO"].set_index("date").close
px = px[px.code != "XJO"]
regime = None
if len(xjo):
    e200 = xjo.ewm(span=200, adjust=False).mean()
    regime = dict(close=round(float(xjo.iloc[-1]), 1), ema200=round(float(e200.iloc[-1]), 1),
                  regime="Bullish" if xjo.iloc[-1] > e200.iloc[-1] else "Caution")

def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(c, n=14):
    d = c.diff(); up = d.clip(lower=0); dn = -d.clip(upper=0)
    au = up.ewm(alpha=1/n, adjust=False).mean(); ad = dn.ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + au / ad)

def any3(s): return bool(s.iloc[-3:].fillna(False).any())

rows, skipped, above200 = [], [], []
for code, g in px.groupby("code"):
    g = g.set_index("date")
    if len(g) < 260 or g.index.max() < asof:
        skipped.append((code, f"last bar {g.index.max().date()}, {len(g)} bars")); continue
    c, h, l, v = g.close, g.high, g.low, g.volume
    turnover = (c * v).rolling(20).mean().iloc[-1]
    above200.append(c.iloc[-1] > ema(c, 200).iloc[-1])
    if turnover < 2e6:
        skipped.append((code, f"turnover ${turnover/1e6:.2f}M < $2M")); continue
    e = {n: ema(c, n) for n in (8, 13, 21, 34, 55)}
    ribbon = (e[8] > e[13]) & (e[13] > e[21]) & (e[21] > e[34]) & (e[34] > e[55])
    rising = np.logical_and.reduce([e[n] > e[n].shift() for n in e])
    s1 = ribbon & rising & (c > e[8])
    w = g.iloc[-252:]; anchor = w.low.idxmin(); a = g.loc[anchor:]
    tp = (a.high + a.low + a.close) / 3
    avwap = (tp * a.volume).cumsum() / a.volume.cumsum()
    s2 = a.close > avwap
    r = rsi(c); s3 = (r >= 50) & (r <= 70) & (r > r.shift())
    macd = ema(c, 12) - ema(c, 26); hist = macd - ema(macd, 9)
    s4 = ((hist > 0) & (hist.shift() <= 0)) | ((hist > hist.shift()) & (hist.shift() > hist.shift(2)))
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    cmf = (mfm.fillna(0) * v).rolling(20).sum() / v.rolling(20).sum()
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    s5 = (cmf > 0.05) & (obv >= obv.rolling(20).max())
    sig = [any3(s) for s in (s1, s2, s3, s4, s5)]
    avgv = v.shift().rolling(20).mean().iloc[-1]
    volratio = v.iloc[-1] / avgv
    brk = bool(c.iloc[-1] > h.shift().rolling(20).max().iloc[-1] and volratio >= 1.5)
    labels = ["Ribbon", "AVWAP", "RSI", "MACD", "CMF+OBV"]
    rows.append(dict(code=code, name=names.get(code, ""), close=round(c.iloc[-1], 3),
        score=sum(sig), signals=", ".join(x for x, f in zip(labels, sig) if f),
        breakout=brk, vol_ratio=round(volratio, 2), rsi=round(r.iloc[-1], 1),
        pct_above_avwap=round((c.iloc[-1] / avwap.iloc[-1] - 1) * 100, 1),
        avwap_anchor=str(anchor.date()), turnover_m=round(turnover / 1e6, 1),
        pct_off_52w_high=round((c.iloc[-1] / w.high.max() - 1) * 100, 1)))

df = pd.DataFrame(rows).sort_values(["score", "breakout", "vol_ratio"], ascending=False)
df.to_csv(f"{out_dir}/confluence_all_{asof.date()}.csv", index=False)
summary = dict(asof=str(asof.date()), xjo=regime, scored=len(df), five=int((df.score == 5).sum()),
    four=int((df.score == 4).sum()), breakouts=int(df.breakout.sum()),
    breadth_above_200ema=round(100 * np.mean(above200), 1), skipped=skipped)
json.dump(summary, open(f"{out_dir}/summary_{asof.date()}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "skipped"}))
print("skipped:", skipped)
print(df.head(15).to_string(index=False))
