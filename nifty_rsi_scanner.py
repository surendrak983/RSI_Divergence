"""
Nifty 50 RSI Divergence Scanner
--------------------------------
Scans all Nifty 50 stocks for RSI divergence on the weekly chart.
Saves:
  - nifty_divergence.png   (chart of signals found)
  - nifty_divergence.csv   (full signal table)

All files save in the SAME folder as this script — works on Windows/Mac/Linux.
"""

import os
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                     # no GUI needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime

# ── Save everything next to this script, not a hardcoded path ──
HERE = os.path.dirname(os.path.abspath(__file__))

# ─── CONFIGURATION ────────────────────────────────────────
INTERVAL  = "1wk"
PERIOD    = "2y"
RSI_LEN   = 14
LEFT      = 5
RIGHT     = 1
MAX_LOOK  = 60
MIN_DELTA = 2.0

# Nifty 50 tickers (NSE)
NIFTY50 = [
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
    "HINDUNILVR.NS","SBIN.NS","BHARTIARTL.NS","ITC.NS","KOTAKBANK.NS",
    "LT.NS","HCLTECH.NS","AXISBANK.NS","ASIANPAINT.NS","MARUTI.NS",
    "SUNPHARMA.NS","TITAN.NS","BAJFINANCE.NS","ULTRACEMCO.NS","WIPRO.NS",
    "NESTLEIND.NS","POWERGRID.NS","NTPC.NS","TECHM.NS","BAJAJFINSV.NS",
    "ADANIENT.NS","ADANIPORTS.NS","ONGC.NS","JSWSTEEL.NS","TATASTEEL.NS",
    "TATAMOTORS.NS","M&M.NS","DRREDDY.NS","GRASIM.NS","BPCL.NS",
    "HINDALCO.NS","CIPLA.NS","DIVISLAB.NS","HEROMOTOCO.NS","COALINDIA.NS",
    "EICHERMOT.NS","BRITANNIA.NS","APOLLOHOSP.NS","TATACONSUM.NS","UPL.NS",
    "SHRIRAMFIN.NS","SBILIFE.NS","HDFCLIFE.NS","INDUSINDBK.NS","LTF.NS",
]

# ─── HELPERS ──────────────────────────────────────────────
def calc_rsi(close, n=14):
    d    = close.diff()
    gain = d.clip(lower=0).ewm(com=n-1, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(com=n-1, adjust=False).mean()
    rs   = gain / loss
    return 100 - 100 / (1 + rs)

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

def fetch(ticker):
    """Download and flatten yfinance MultiIndex safely."""
    raw = yf.download(ticker, period=PERIOD, interval=INTERVAL,
                      auto_adjust=True, progress=False)
    if raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.xs(ticker, axis=1, level=1)
        raw.columns.name = None
    return raw

def find_divergences(df):
    """Return list of divergence signal dicts for one stock."""
    close    = df["Close"].astype(float)
    rsi_s    = calc_rsi(close, RSI_LEN)
    c        = close.to_numpy(dtype=float)
    rsi_arr  = rsi_s.to_numpy(dtype=float)
    ph_arr   = pivot_high(c, LEFT, RIGHT)
    pl_arr   = pivot_low(c,  LEFT, RIGHT)
    dates    = df.index

    sigs   = []
    prev_h = prev_l = None

    for i in range(len(c)):
        ph, pl, rv, cv = ph_arr[i], pl_arr[i], rsi_arr[i], c[i]

        if not np.isnan(ph):
            if prev_h:
                gap  = i - prev_h["i"]
                diff = abs(rv - prev_h["rsi"])
                if gap <= MAX_LOOK and diff >= MIN_DELTA:
                    if ph > prev_h["p"] and rv < prev_h["rsi"]:
                        sigs.append(dict(date=dates[i], type="Regular Bearish",
                                         price=round(cv,2), rsi=round(rv,1)))
                    if ph < prev_h["p"] and rv > prev_h["rsi"]:
                        sigs.append(dict(date=dates[i], type="Hidden Bearish",
                                         price=round(cv,2), rsi=round(rv,1)))
            prev_h = {"i":i, "p":ph, "rsi":rv}

        if not np.isnan(pl):
            if prev_l:
                gap  = i - prev_l["i"]
                diff = abs(rv - prev_l["rsi"])
                if gap <= MAX_LOOK and diff >= MIN_DELTA:
                    if pl < prev_l["p"] and rv > prev_l["rsi"]:
                        sigs.append(dict(date=dates[i], type="Regular Bullish",
                                         price=round(cv,2), rsi=round(rv,1)))
                    if pl > prev_l["p"] and rv < prev_l["rsi"]:
                        sigs.append(dict(date=dates[i], type="Hidden Bullish",
                                         price=round(cv,2), rsi=round(rv,1)))
            prev_l = {"i":i, "p":pl, "rsi":rv}

    return sigs

# ─── SCAN ─────────────────────────────────────────────────
print(f"\nScanning {len(NIFTY50)} Nifty 50 stocks  [{INTERVAL}]  ...\n")
all_rows = []

for ticker in NIFTY50:
    short = ticker.replace(".NS","")
    df    = fetch(ticker)
    if df is None or len(df) < 30:
        print(f"  {short:<16}  skip (no data)")
        continue

    sigs = find_divergences(df)
    # keep only signals from the last 10 bars (recent)
    recent = [s for s in sigs if s["date"] >= df.index[-10]]

    if recent:
        for s in recent:
            all_rows.append({"Stock": short, **s})
        print(f"  {short:<16}  {len(recent)} signal(s)  ← {recent[-1]['type']}")
    else:
        print(f"  {short:<16}  —")

# ─── RESULTS TABLE ────────────────────────────────────────
print("\n")
if not all_rows:
    print("No recent divergences found across Nifty 50.")
else:
    res = pd.DataFrame(all_rows).sort_values("date", ascending=False)
    res["date"] = res["date"].dt.date

    csv_path = os.path.join(HERE, "nifty_divergence.csv")
    res.to_csv(csv_path, index=False)

    print("=" * 62)
    print(f"  RECENT RSI DIVERGENCES — Nifty 50  [{datetime.today().date()}]")
    print("=" * 62)
    print(res.to_string(index=False))
    print(f"\n  CSV saved → {csv_path}")

    # ─── CHART ────────────────────────────────────────────
    # Count by type
    type_counts = res["Type"].value_counts()

    # Color map
    color_map = {
        "Regular Bullish" : "#26a69a",
        "Hidden Bullish"  : "#80cbc4",
        "Regular Bearish" : "#ef5350",
        "Hidden Bearish"  : "#ef9a9a",
    }

    fig = plt.figure(figsize=(14, 8), facecolor="#1a1a2e")
    gs  = gridspec.GridSpec(2, 2, figure=fig,
                            hspace=0.45, wspace=0.35,
                            left=0.07, right=0.97,
                            top=0.88,  bottom=0.08)

    # ── Panel 1: Signal count by type (bar) ───────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#16213e")
    bars = ax1.bar(type_counts.index,
                   type_counts.values,
                   color=[color_map.get(t, "#888") for t in type_counts.index],
                   edgecolor="none", width=0.55)
    ax1.set_title("Signal count by type", color="white", fontsize=11, pad=8)
    ax1.tick_params(colors="gray", labelsize=8)
    ax1.set_xticklabels(type_counts.index, rotation=20, ha="right", color="gray")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#334")
    for bar, val in zip(bars, type_counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.05,
                 str(val), ha="center", va="bottom", color="white", fontsize=10)

    # ── Panel 2: Stocks with signals (horizontal bar) ─────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#16213e")
    stock_counts = res["Stock"].value_counts().head(15)
    colors_bar   = ["#ef5350" if any(
                        "Bear" in t for t in res[res.Stock==s]["type"].values
                    ) else "#26a69a" for s in stock_counts.index]
    ax2.barh(stock_counts.index[::-1], stock_counts.values[::-1],
             color=colors_bar[::-1], edgecolor="none", height=0.6)
    ax2.set_title("Stocks with recent signals", color="white", fontsize=11, pad=8)
    ax2.tick_params(colors="gray", labelsize=8)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#334")

    # ── Panel 3: Signal table ─────────────────────────────
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_facecolor("#16213e")
    ax3.axis("off")
    display_cols = ["Stock", "date", "type", "price", "rsi"]
    display_df   = res[display_cols].head(20).copy()
    display_df.columns = ["Stock", "Date", "Type", "Price ₹", "RSI"]

    tbl = ax3.table(
        cellText  = display_df.values,
        colLabels = display_df.columns,
        loc       = "center",
        cellLoc   = "center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.4)

    # Style header
    for j in range(len(display_df.columns)):
        tbl[0, j].set_facecolor("#0f3460")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # Style rows
    for row_i in range(1, len(display_df) + 1):
        sig_type = display_df.iloc[row_i - 1]["Type"]
        row_color = "#1a2a1a" if "Bull" in sig_type else "#2a1a1a"
        txt_color = color_map.get(sig_type, "white")
        for col_j in range(len(display_df.columns)):
            cell = tbl[row_i, col_j]
            cell.set_facecolor(row_color)
            cell.set_edgecolor("#334")
            cell.set_text_props(color=txt_color if col_j == 2 else "#ccc")

    ax3.set_title("Signal detail (latest 20)", color="white",
                  fontsize=11, pad=12, loc="left", x=0.01)

    # ── Main title ────────────────────────────────────────
    fig.suptitle(
        f"Nifty 50 — RSI Divergence Scanner  |  Weekly  |  {datetime.today().date()}",
        color="white", fontsize=13, fontweight="bold", y=0.97
    )

    png_path = os.path.join(HERE, "nifty_divergence.png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Chart saved → {png_path}")
