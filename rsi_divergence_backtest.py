"""
RSI Divergence Backtest — Adani  |  Weekly vs Daily Comparison
---------------------------------------------------------------
Runs the same divergence logic on both timeframes and prints
a side-by-side comparison of win rate, avg return, and Sharpe.

Output:
  rsi_divergence_weekly.csv   (saved next to this script)
  rsi_divergence_daily.csv    (saved next to this script)
"""

import os
import yfinance as yf
import pandas as pd
import numpy as np

# ── Files always save next to this script (Windows safe) ──
HERE = os.path.dirname(os.path.abspath(__file__))

# ─── CONFIGURATION ────────────────────────────────────────
TICKER    = "ADANIENT.NS"
RSI_LEN   = 14
LEFT      = 5
RIGHT     = 1
MAX_LOOK  = 60       # max bars between pivots
MIN_DELTA = 2.0      # min RSI difference to qualify

# Hold period differs per timeframe — apples-to-apples comparison
# Weekly: hold 4 bars (~1 month)
# Daily : hold 10 bars (~2 weeks)
TIMEFRAMES = [
    {"interval": "1wk", "period": "5y",  "hold": 4,  "label": "Weekly"},
    {"interval": "1d",  "period": "2y",  "hold": 10, "label": "Daily"},
]


# ─── HELPERS ──────────────────────────────────────────────
def calc_rsi(close, n=14):
    d    = close.diff()
    gain = d.clip(lower=0).ewm(com=n - 1, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(com=n - 1, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)

def pivot_high(vals, left, right):
    ph = np.full(len(vals), np.nan)
    for i in range(left, len(vals) - right):
        w = vals[i - left : i + right + 1]
        if vals[i] == w.max():
            ph[i] = vals[i]
    return ph

def pivot_low(vals, left, right):
    pl = np.full(len(vals), np.nan)
    for i in range(left, len(vals) - right):
        w = vals[i - left : i + right + 1]
        if vals[i] == w.min():
            pl[i] = vals[i]
    return pl

def fetch(ticker, period, interval):
    raw = yf.download(ticker, period=period, interval=interval,
                      auto_adjust=True, progress=False)
    if raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.xs(ticker, axis=1, level=1)
        raw.columns.name = None
    return raw

def find_signals(close_arr, rsi_arr, ph_arr, pl_arr, dates):
    signals = []
    prev_h  = None
    prev_l  = None

    for i in range(len(close_arr)):
        ph_val  = ph_arr[i]
        pl_val  = pl_arr[i]
        rsi_val = rsi_arr[i]
        cls_val = close_arr[i]

        if not np.isnan(ph_val):
            if prev_h is not None:
                gap  = i - prev_h["i"]
                diff = abs(rsi_val - prev_h["rsi"])
                if gap <= MAX_LOOK and diff >= MIN_DELTA:
                    if ph_val > prev_h["p"] and rsi_val < prev_h["rsi"]:
                        signals.append(dict(bar=i, date=dates[i],
                            type="Regular Bearish", entry=cls_val, rsi=rsi_val))
                    if ph_val < prev_h["p"] and rsi_val > prev_h["rsi"]:
                        signals.append(dict(bar=i, date=dates[i],
                            type="Hidden Bearish", entry=cls_val, rsi=rsi_val))
            prev_h = {"i": i, "p": ph_val, "rsi": rsi_val}

        if not np.isnan(pl_val):
            if prev_l is not None:
                gap  = i - prev_l["i"]
                diff = abs(rsi_val - prev_l["rsi"])
                if gap <= MAX_LOOK and diff >= MIN_DELTA:
                    if pl_val < prev_l["p"] and rsi_val > prev_l["rsi"]:
                        signals.append(dict(bar=i, date=dates[i],
                            type="Regular Bullish", entry=cls_val, rsi=rsi_val))
                    if pl_val > prev_l["p"] and rsi_val < prev_l["rsi"]:
                        signals.append(dict(bar=i, date=dates[i],
                            type="Hidden Bullish", entry=cls_val, rsi=rsi_val))
            prev_l = {"i": i, "p": pl_val, "rsi": rsi_val}

    return signals

def score_signals(signals, close_arr, dates, hold_bars):
    results = []
    for s in signals:
        end_i      = min(s["bar"] + hold_bars, len(close_arr) - 1)
        exit_price = close_arr[end_i]
        raw_pct    = (exit_price - s["entry"]) / s["entry"] * 100
        pct        = -raw_pct if "Bearish" in s["type"] else raw_pct
        results.append({
            "Type"        : s["type"],
            "Signal Date" : s["date"].date(),
            "Exit Date"   : dates[end_i].date(),
            "Entry ₹"     : round(s["entry"], 2),
            "Exit ₹"      : round(exit_price, 2),
            "RSI"         : round(s["rsi"], 1),
            "Return %"    : round(pct, 2),
            "Win"         : pct > 0,
        })
    return pd.DataFrame(results)

def print_summary(res, label, hold):
    ORDER = ["Regular Bullish", "Hidden Bullish", "Regular Bearish", "Hidden Bearish"]
    print(f"\n{'=' * 62}")
    print(f"  {label.upper()}  |  {TICKER}  |  Hold = {hold} bars")
    print(f"{'=' * 62}")
    summary_rows = []
    for sig_type in ORDER:
        g = res[res["Type"] == sig_type]
        if g.empty:
            continue
        total    = len(g)
        wins     = int(g["Win"].sum())
        win_rate = wins / total * 100
        avg_ret  = g["Return %"].mean()
        best     = g["Return %"].max()
        worst    = g["Return %"].min()
        std      = g["Return %"].std()
        sharpe   = round(avg_ret / std, 2) if std and std != 0 else 0
        summary_rows.append({
            "Type": sig_type, "Signals": total,
            "Win%": round(win_rate, 1), "Avg%": round(avg_ret, 2),
            "Best%": round(best, 2), "Worst%": round(worst, 2),
            "Sharpe": sharpe,
        })
        print(f"\n  {sig_type.upper()}")
        print(f"  {'─' * 40}")
        print(f"  Signals  : {total}")
        print(f"  Win Rate : {win_rate:.1f}%  ({wins}/{total})")
        print(f"  Avg Ret  : {avg_ret:+.2f}%")
        print(f"  Best     : {best:+.2f}%")
        print(f"  Worst    : {worst:+.2f}%")
        print(f"  Sharpe   : {sharpe:.2f}")
    return pd.DataFrame(summary_rows)


# ─── RUN BOTH TIMEFRAMES ──────────────────────────────────
summaries = {}
details   = {}

for tf in TIMEFRAMES:
    label    = tf["label"]
    interval = tf["interval"]
    period   = tf["period"]
    hold     = tf["hold"]

    print(f"\nDownloading {TICKER}  [{interval}]  ({period}) ...")
    df = fetch(TICKER, period, interval)

    if df is None or len(df) < 30:
        print(f"  Not enough data for {label}. Skipping.")
        continue

    print(f"  {len(df)} bars  |  {df.index[0].date()} → {df.index[-1].date()}")

    close_arr = df["Close"].astype(float).to_numpy()
    rsi_arr   = calc_rsi(df["Close"].astype(float), RSI_LEN).to_numpy()
    ph_arr    = pivot_high(close_arr, LEFT, RIGHT)
    pl_arr    = pivot_low(close_arr,  LEFT, RIGHT)
    dates     = df.index

    signals = find_signals(close_arr, rsi_arr, ph_arr, pl_arr, dates)

    if not signals:
        print(f"  No signals found for {label}.")
        continue

    res              = score_signals(signals, close_arr, dates, hold)
    summaries[label] = print_summary(res, label, hold)
    details[label]   = res

    # Detail table
    print(f"\n  ALL {label.upper()} SIGNALS")
    print(f"  {'─' * 58}")
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 120)
    print(res.drop(columns=["Win"]).to_string(index=False))

    # Save CSV
    fname = os.path.join(HERE, f"rsi_divergence_{label.lower()}.csv")
    res.to_csv(fname, index=False)
    print(f"\n  Saved → {fname}")


# ─── SIDE-BY-SIDE COMPARISON ──────────────────────────────
if len(summaries) == 2:
    print(f"\n\n{'=' * 62}")
    print("  WEEKLY vs DAILY — SIDE BY SIDE COMPARISON")
    print(f"{'=' * 62}")

    w = summaries["Weekly"].set_index("Type")
    d = summaries["Daily"].set_index("Type")
    all_types = list(dict.fromkeys(list(w.index) + list(d.index)))

    header = f"  {'Type':<20}  {'Weekly':>8}  {'Daily':>8}"
    metrics = [("Signals","Signals"), ("Win%","Win%"),
               ("Avg%","Avg%"), ("Sharpe","Sharpe")]

    for metric_label, col in metrics:
        print(f"\n  ── {metric_label} ──")
        print(f"  {'Signal Type':<22} {'Weekly':>9} {'Daily':>9}")
        print(f"  {'─'*44}")
        for t in all_types:
            wv = w.loc[t, col] if t in w.index else "—"
            dv = d.loc[t, col] if t in d.index else "—"
            wstr = f"{wv:>+.1f}" if isinstance(wv, float) else str(wv)
            dstr = f"{dv:>+.1f}" if isinstance(dv, float) else str(dv)
            print(f"  {t:<22} {wstr:>9} {dstr:>9}")

    print(f"\n{'=' * 62}")
    print("  VERDICT")
    print(f"{'=' * 62}")
    for t in all_types:
        if t in w.index and t in d.index:
            ww = w.loc[t, "Win%"]
            dw = d.loc[t, "Win%"]
            better = "Weekly" if ww >= dw else "Daily "
            print(f"  {t:<22}  →  {better} wins  "
                  f"({ww:.1f}% vs {dw:.1f}%)")
