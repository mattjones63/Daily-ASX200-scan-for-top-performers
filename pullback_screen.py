"""ASX 200 daily screen: pullbacks inside an uptrend.

Idea: buy a short, sharp dip in a stock that is already trending up, instead of
buying after a run-up. In the Dec 2025 - Dec 2026 test this beat the average
ASX 200 stock by about 0.8% over 20 trading days (small edge, one year of data).

Rules (all on daily bars)
  Universe : ASX 200, 20-day average turnover >= $2M, >= 253 bars of history.
  Uptrend  : close > 200-day EMA, and 12-1 month momentum > 0
             (price 21 days ago above price 252 days ago).
  Trigger  : RSI(2) < 10  -> "BUY SIGNAL"
  Watch    : RSI(2) 10-25 -> "Watch" (close to triggering)
  Ranking  : signal first, then 12-1 month momentum (strongest trend first).
  Exit guide (not tested here): close above the 5-day SMA, or 20 trading days.

Usage
  python pullback_screen.py history.csv constituents.csv out_dir            # today's screen
  python pullback_screen.py history.csv constituents.csv out_dir --backtest # validate
history.csv columns: date,code,open,high,low,close,volume (XJO rows optional, code "XJO").
"""
import sys, json
import numpy as np, pandas as pd

TURNOVER_MIN = 2e6
RSI2_BUY, RSI2_WATCH = 10, 25
TOP_N = 15


def ema(s, n): return s.ewm(span=n, adjust=False).mean()


def rsi(c, n):
    d = c.diff()
    au = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    ad = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + au / ad)


def features(g):
    """Indicator columns for one stock (index = date)."""
    o, c, h, v = g.open, g.close, g.high, g.volume
    e200 = ema(c, 200)
    f = pd.DataFrame(index=g.index)
    f["close"] = c
    f["turnover"] = (c * v).rolling(20).mean()
    f["valid"] = c.rolling(253).count() == 253
    f["ema200"] = e200
    f["pct_above_ema200"] = (c / e200 - 1) * 100
    f["mom_12_1"] = (c.shift(21) / c.shift(252) - 1) * 100
    f["rsi2"] = rsi(c, 2)
    f["rsi14"] = rsi(c, 14)
    f["chg_5d"] = (c / c.shift(5) - 1) * 100
    f["vol_ratio"] = v / v.shift().rolling(20).mean()
    f["sma5"] = c.rolling(5).mean()
    f["pct_off_52w_high"] = (c / h.rolling(252).max() - 1) * 100
    f["uptrend"] = (c > e200) & (f.mom_12_1 > 0)
    f["status"] = np.select(
        [f.uptrend & (f.rsi2 < RSI2_BUY), f.uptrend & (f.rsi2 < RSI2_WATCH)],
        ["BUY SIGNAL", "Watch"], "")
    for k in (5, 10, 20):  # forward returns, entry at next open (backtest only)
        f[f"r{k}"] = c.shift(-k) / o.shift(-1) - 1
    return f


def load(prices_path):
    px = pd.read_csv(prices_path, parse_dates=["date"]).sort_values(["code", "date"])
    px["volume"] = px.volume.astype(float)
    xjo = px[px.code == "XJO"].set_index("date").close
    return px[px.code != "XJO"], xjo


def all_features(px):
    out = []
    for code, g in px.groupby("code"):
        if len(g) < 260: continue
        f = features(g.set_index("date")); f["code"] = code
        out.append(f)
    return pd.concat(out).reset_index()


def rank(day):
    day = day[day.status != ""].copy()
    day["sig"] = (day.status == "BUY SIGNAL").astype(int)
    return day.sort_values(["sig", "mom_12_1"], ascending=False)


def screen(px, xjo, cons, out_dir):
    names = dict(zip(cons.code, cons.company))
    asof = px.date.max()
    d = all_features(px)
    last = d[d.date == asof]
    stale = sorted(set(px.code) - set(last.code))
    thin = last[~last.valid].code.tolist()
    low_t = last[last.valid & (last.turnover < TURNOVER_MIN)].code.tolist()
    u = last[last.valid & (last.turnover >= TURNOVER_MIN)]
    regime = None
    if len(xjo):
        e = ema(xjo, 200)
        regime = dict(close=round(float(xjo.iloc[-1]), 1), ema200=round(float(e.iloc[-1]), 1),
                      regime="Bullish" if xjo.iloc[-1] > e.iloc[-1] else "Caution")
    r = rank(u)
    r.insert(0, "rank", range(1, len(r) + 1))
    r["name"] = r.code.map(names).fillna("").str.title()
    r["exit_above"] = r.sma5.round(3)
    cols = ["rank", "code", "name", "status", "close", "rsi2", "rsi14", "chg_5d", "pct_above_ema200",
            "mom_12_1", "pct_off_52w_high", "vol_ratio", "turnover", "exit_above"]
    r = r[cols].round({"close": 3, "rsi2": 1, "rsi14": 1, "chg_5d": 1, "pct_above_ema200": 1,
                       "mom_12_1": 1, "pct_off_52w_high": 1, "vol_ratio": 2})
    r["turnover"] = (r.turnover / 1e6).round(1)
    r = r.rename(columns={"turnover": "turnover_m"})
    tag = asof.date()
    r.to_csv(f"{out_dir}/pullback_all_{tag}.csv", index=False)
    summary = dict(asof=str(tag), xjo=regime, universe=len(u),
                   in_uptrend=int(u.uptrend.sum()), buy_signals=int((r.status == "BUY SIGNAL").sum()),
                   watch=int((r.status == "Watch").sum()),
                   skipped=dict(stale=stale, short_history=thin, turnover_below_2m=low_t))
    json.dump(summary, open(f"{out_dir}/pullback_summary_{tag}.json", "w"), indent=1)
    return r, summary


def enrich(r, asof):
    """Sector and estimated ex-dividend date (last year's ex-date + 1 year) from Yahoo."""
    import yfinance as yf
    r = r.copy(); r["sector"] = ""; r["exdiv_14d"] = ""
    for i in r.index:
        t = yf.Ticker(r.at[i, "code"] + ".AX")
        try: r.at[i, "sector"] = t.info.get("sector", "") or ""
        except Exception: pass
        try:
            flag = "None found (est.)"
            for x in t.dividends.index:
                nxt = pd.Timestamp(x.date()) + pd.DateOffset(years=1)
                if asof <= nxt <= asof + pd.Timedelta(days=14): flag = f"Ex-div est. ~{nxt.date()}"
            r.at[i, "exdiv_14d"] = flag
        except Exception: r.at[i, "exdiv_14d"] = "Unknown"
    return r


def markdown(r, s):
    x = s["xjo"] or {}
    out = [f"# ASX 200 pullback-in-uptrend screen, data to {s['asof']}", "",
           f"XJO {x.get('close')} vs 200 EMA {x.get('ema200')}: **{x.get('regime')}**. "
           f"{s['in_uptrend']} of {s['universe']} liquid stocks are in an uptrend; "
           f"**{s['buy_signals']} buy signals**, {s['watch']} on watch.", "",
           "| # | Code | Name | Sector | Status | Close | RSI(2) | 5-day % | % above 200 EMA | 12-1m mom % | Vol ratio | Exit when close > | Ex-div (est.) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, q in r.iterrows():
        out.append(f"| {q['rank']} | {q.code} | {q['name']} | {q.sector} | {q.status} | {q.close} | {q.rsi2} | {q.chg_5d} | "
                   f"{q.pct_above_ema200} | {q.mom_12_1} | {q.vol_ratio} | {q.exit_above} | {q.exdiv_14d} |")
    out += ["", "Buy signal = close above 200 EMA, 12-1 month momentum positive, RSI(2) below 10. "
            "Watch = same trend, RSI(2) 10-25. Exit guide: first close above the 5-day average, or 20 trading days.",
            f"Skipped: {s['skipped']}", "", "Not financial advice."]
    return "\n".join(out)


def backtest(px, out_dir):
    d = all_features(px)
    d = d[d.valid & (d.turnover >= TURNOVER_MIN)].copy()
    for k in (5, 10, 20):
        d[f"x{k}"] = d[f"r{k}"] - d.groupby("date")[f"r{k}"].transform("mean")
    rows = []

    def rep(name, p):
        row = dict(rule=name, picks=len(p), days=p.date.nunique())
        for k in (10, 20):
            s, x = p[f"r{k}"].dropna(), p[f"x{k}"].dropna()
            row[f"up_{k}d_%"] = round(100 * (s > 0).mean(), 1)
            row[f"avg_{k}d_%"] = round(100 * s.mean(), 2)
            row[f"beat_avg_stock_{k}d_%"] = round(100 * (x > 0).mean(), 1)
            row[f"excess_{k}d_%"] = round(100 * x.mean(), 2)
        rows.append(row)

    rep("Average ASX 200 stock", d)
    buys = d[d.status == "BUY SIGNAL"]
    rep("All BUY SIGNALs (this screen)", buys)
    top5 = buys.sort_values(["date", "mom_12_1"], ascending=[True, False]).groupby("date").head(5)
    rep("Top 5 BUY SIGNALs by momentum", top5)
    old = d[(d.close > d.ema200) & (d.rsi2 < 10)]
    rep("Earlier test rule (>200 EMA, RSI2<10, no momentum filter)", old)
    rep("Watch list (RSI2 10-25)", d[d.status == "Watch"])
    res = pd.DataFrame(rows)
    res.to_csv(f"{out_dir}/pullback_backtest_stats.csv", index=False)
    return res, d.date.min().date(), d.date.max().date()


if __name__ == "__main__":
    prices_path, cons_path, out_dir = sys.argv[1:4]
    px, xjo = load(prices_path)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if "--backtest" in sys.argv:
        res, a, b = backtest(px, out_dir)
        print(f"Signals from {a} to {b}"); print(res.to_string(index=False))
    else:
        cons = pd.read_csv(cons_path, dtype=str)
        r, s = screen(px, xjo, cons, out_dir)
        print(json.dumps({k: v for k, v in s.items() if k != "skipped"})); print("skipped:", s["skipped"])
        top = enrich(r.head(TOP_N), pd.Timestamp(s["asof"]))
        top.to_csv(f"{out_dir}/pullback_top{TOP_N}_{s['asof']}.csv", index=False)
        open(f"{out_dir}/pullback_top{TOP_N}_{s['asof']}.md", "w").write(markdown(top, s))
        print(top.to_string(index=False))
