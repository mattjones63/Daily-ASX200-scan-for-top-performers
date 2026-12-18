#!/usr/bin/env python3
"""Incrementally update daily ASX 200 price history (raw OHLCV, AUD) from Yahoo via yfinance.
Usage: python asx200_update.py --constituents asx200_constituents.csv --output asx200_prices.csv"""
import argparse, sys, time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf

SYDNEY = ZoneInfo("Australia/Sydney")
ASX_CLOSE_HHMM = (16, 30)
COLS = ["open", "high", "low", "close", "volume"]
OUT_COLS = ["date", "code"] + COLS

def load_constituents(path):
    df = pd.read_csv(path, dtype=str).dropna(subset=["code", "yahoo_ticker"])
    df["code"] = df["code"].str.strip().str.upper()
    df["yahoo_ticker"] = df["yahoo_ticker"].str.strip().str.upper()
    return df.drop_duplicates("code")

def last_complete_session():
    now = datetime.now(SYDNEY)
    d = now.date()
    if now.weekday() >= 5 or (now.hour, now.minute) < ASX_CLOSE_HHMM:
        d -= timedelta(days=1)
    return d

def load_existing(path):
    if not path.exists():
        return pd.DataFrame(columns=OUT_COLS)
    return pd.read_csv(path, dtype={"code": str, "date": str})

def tidy(raw, fallback_ticker):
    if raw is None or raw.empty:
        return pd.DataFrame(columns=OUT_COLS)
    if not isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = pd.MultiIndex.from_product([[fallback_ticker], raw.columns])
    frames = []
    for ticker in raw.columns.get_level_values(0).unique():
        sub = raw[ticker]
        if "Close" not in sub.columns:
            continue
        sub = sub.rename(columns=str.lower)
        sub = sub[[c for c in COLS if c in sub.columns]].dropna(subset=["close"])
        if sub.empty:
            continue
        idx = pd.to_datetime(sub.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        sub = sub.assign(date=idx.normalize().strftime("%Y-%m-%d"), code=ticker.removesuffix(".AX"))
        frames.append(sub.reset_index(drop=True))
    if not frames:
        return pd.DataFrame(columns=OUT_COLS)
    out = pd.concat(frames, ignore_index=True)
    for c in COLS:
        if c not in out:
            out[c] = pd.NA
    return out[OUT_COLS]

def download_batch(tickers, start, end, retries=3):
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(tickers, start=start, end=end, interval="1d", auto_adjust=False,
                              group_by="ticker", threads=True, progress=False)
            df = tidy(raw, tickers[0])
            if not df.empty:
                return df
            reason = "no data returned"
        except Exception as exc:
            reason = str(exc)
        if attempt < retries:
            wait = 5 * attempt
            print(f"  batch problem ({reason}); retry {attempt}/{retries - 1} in {wait}s")
            time.sleep(wait)
    return pd.DataFrame(columns=OUT_COLS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--constituents", default="asx200_constituents.csv")
    ap.add_argument("--output", default="asx200_prices.csv")
    ap.add_argument("--months", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    cons_path, out_path = Path(args.constituents), Path(args.output)
    if not cons_path.exists():
        print(f"Constituents file not found: {cons_path}"); return 1
    cons = load_constituents(cons_path)
    existing = pd.DataFrame(columns=OUT_COLS) if args.rebuild else load_existing(out_path)
    session = last_complete_session()
    initial_start = (pd.Timestamp(session) - pd.DateOffset(months=args.months)).date()
    last_dates = existing.groupby("code")["date"].max().to_dict() if not existing.empty else {}
    groups = {}
    for code, ticker in zip(cons["code"], cons["yahoo_ticker"]):
        start = (datetime.strptime(last_dates[code], "%Y-%m-%d").date() + timedelta(days=1)) if code in last_dates else initial_start
        if start <= session:
            groups.setdefault(start, []).append(ticker)
    if not groups:
        print(f"Already up to date through {session}."); return 0
    end = session + timedelta(days=1)
    new_frames = []
    for start, tickers in sorted(groups.items()):
        print(f"Fetching {len(tickers)} stocks from {start} to {session}")
        for i in range(0, len(tickers), args.batch_size):
            df = download_batch(tickers[i:i + args.batch_size], start.isoformat(), end.isoformat())
            if not df.empty:
                new_frames.append(df)
            time.sleep(1)
    new = pd.concat(new_frames, ignore_index=True) if new_frames else pd.DataFrame(columns=OUT_COLS)
    if new.empty and existing.empty:
        print("\nNo data could be downloaded. Nothing written."); return 2
    if new.empty:
        print(f"\nNo new rows returned. latest date {existing['date'].max()}."); return 0
    combined = pd.concat([existing, new], ignore_index=True)
    combined = combined.drop_duplicates(["date", "code"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
    for c in ["open", "high", "low", "close"]:
        combined[c] = pd.to_numeric(combined[c], errors="coerce").round(4)
    tmp = out_path.with_suffix(".tmp"); combined.to_csv(tmp, index=False); tmp.replace(out_path)
    added = len(combined) - len(existing)
    got = set(new["code"])
    wanted = {t.removesuffix(".AX") for ts in groups.values() for t in ts}
    missing = sorted(wanted - got)
    print(f"\nAdded {added:,} rows. File now has {len(combined):,} rows for {combined['code'].nunique()} stocks, through {combined['date'].max()}.")
    if missing:
        print(f"No new data returned for {len(missing)} stocks: {', '.join(missing)}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
