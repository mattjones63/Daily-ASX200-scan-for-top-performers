"""Fetch 24 months of daily bars for ASX 200 constituents + XJO via yfinance.
Usage: python fetch_history.py constituents.csv out_history.csv
Drops today's bar if the ASX session (closes 16:10 AEST/AEDT, auction ~16:12) isn't finished."""
import sys, pandas as pd, yfinance as yf
from datetime import datetime
from zoneinfo import ZoneInfo
cons = pd.read_csv(sys.argv[1], dtype=str)
tickers = list(cons.yahoo_ticker) + ["^AXJO"]
code_of = dict(zip(cons.yahoo_ticker, cons.code)); code_of["^AXJO"] = "XJO"
raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=False, group_by="ticker",
                  progress=False, threads=True)
now = datetime.now(ZoneInfo("Australia/Sydney"))
cut = pd.Timestamp(now.date()) if now.hour < 17 else pd.Timestamp(now.date()) + pd.Timedelta(days=1)
rows, missing = [], []
for t in tickers:
    try: g = raw[t].dropna(subset=["Close"])
    except KeyError: g = pd.DataFrame()
    g = g[g.index < cut]
    if t != "^AXJO": g = g[g.Volume > 0]
    if g.empty: missing.append(t); continue
    out = pd.DataFrame({"date": g.index.strftime("%Y-%m-%d"), "code": code_of[t],
        "open": g.Open.round(4), "high": g.High.round(4), "low": g.Low.round(4),
        "close": g.Close.round(4), "volume": g.Volume.astype("int64")})
    rows.append(out)
df = pd.concat(rows).sort_values(["code", "date"])
df.to_csv(sys.argv[2], index=False)
print(f"rows={len(df)} codes={df.code.nunique()} last={df.date.max()} missing={missing}")
