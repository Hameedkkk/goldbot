# XAUUSD Automatic MT5 Trader (Fixed Lot + ML Filters)

This project builds an automatic gold trader for MetaTrader 5 with:

- Fixed lot size execution
- XGBoost signal filter
- ATR-adaptive TP/SL
- LSTM confirmation layer
- News sentiment filter
- Anomaly detection (IsolationForest)

## Important Platform Note

The `MetaTrader5` Python package is generally practical on Windows environments where MT5 is installed.
If you are on Linux, **see [LINUX_SETUP.md](LINUX_SETUP.md)** for step-by-step instructions. TL;DR: set up locally on Linux, then run on Windows/VPS with MT5.

## Setup

**On Linux?** → [LINUX_SETUP.md](LINUX_SETUP.md) (full step-by-step guide)

**Quick Start (Windows with MT5):**

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy config and fill MT5 credentials:

```bash
cp config.example.yaml config.yaml
```

4. Train and run live:

```bash
python -m src.main --config config.yaml --mode train-live --epochs 8
```

Or run only live from saved models:

```bash
python -m src.main --config config.yaml --mode live
```

## How The Entry Decision Works

A trade is allowed only if all filters pass:

1. Base direction from EMA trend (`ema_9` vs `ema_21`)
2. XGBoost probability passes threshold
3. LSTM confirmation passes threshold
4. Sentiment filter does not contradict direction
5. Anomaly score is below limit

Then TP/SL are computed from ATR:

- `SL distance = max(ATR * atr_sl_multiplier, min_stop_points * point)`
- `TP distance = max(ATR * atr_tp_multiplier, min_stop_points * point)`

## Risk Notice

No strategy can guarantee a fixed win rate or continuous profits.
Backtest and forward test on demo before real funds.
