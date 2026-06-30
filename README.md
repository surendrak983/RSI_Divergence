# RSI Divergence — Indian Equities

Detect, backtest, and scan RSI divergence signals on NSE/BSE stocks.

## Files

| File | Purpose |
|---|---|
| `rsi_divergence.pine` | TradingView Pine Script v6 — plots divergence on chart |
| `rsi_divergence_backtest.py` | Backtest Regular + Hidden divergence on Adani (Weekly vs Daily) |
| `nifty_rsi_scanner.py` | Scan all Nifty 50 stocks for recent RSI divergence signals |

## Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Backtest Adani — Weekly vs Daily
```bash
python rsi_divergence_backtest.py
```
Outputs:
- Console summary (win rate, avg return, Sharpe per signal type)
- `rsi_divergence_weekly.csv`
- `rsi_divergence_daily.csv`

### Scan Nifty 50
```bash
python nifty_rsi_scanner.py
```
Outputs:
- Console table of all recent divergences found
- `nifty_divergence.csv`
- `nifty_divergence.png` (chart)

### Pine Script
Paste `rsi_divergence.pine` into TradingView Pine Editor and click **Add to chart**.

## Signal Types

| Signal | Price | RSI | Meaning |
|---|---|---|---|
| Regular Bullish | Lower Low | Higher Low | Selling pressure weakening — reversal up |
| Hidden Bullish | Higher Low | Lower Low | Pullback in uptrend — continuation up |
| Regular Bearish | Higher High | Lower High | Buying pressure weakening — reversal down |
| Hidden Bearish | Lower High | Higher High | Bounce in downtrend — continuation down |

## Configuration

Edit the top of each script to change ticker, timeframe, or parameters:

```python
TICKER    = "ADANIENT.NS"   # any NSE/BSE ticker
INTERVAL  = "1wk"           # 1d, 1wk, 1mo
RSI_LEN   = 14
LEFT      = 5               # pivot left bars
RIGHT     = 1               # pivot right bars
MAX_LOOK  = 60              # max bars between pivots
MIN_DELTA = 2.0             # min RSI difference to qualify
```
