from __future__ import annotations

import numpy as np
import pandas as pd


TIMEFRAME_MAP = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    gain_ema = pd.Series(gain, index=close.index).ewm(alpha=1 / period, adjust=False).mean()
    loss_ema = pd.Series(loss, index=close.index).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain_ema / loss_ema.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def build_features(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    out = df.copy()

    out["ret_1"] = out["close"].pct_change(1)
    out["ret_3"] = out["close"].pct_change(3)
    out["ret_5"] = out["close"].pct_change(5)

    out["ema_9"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema_21"] = out["close"].ewm(span=21, adjust=False).mean()
    out["ema_55"] = out["close"].ewm(span=55, adjust=False).mean()

    out["ema_trend"] = (out["ema_9"] - out["ema_21"]) / out["close"]
    out["ema_bias"] = (out["ema_21"] - out["ema_55"]) / out["close"]

    out["rsi_14"] = compute_rsi(out["close"], 14)
    out["atr"] = compute_atr(out, atr_period)
    out["range_norm"] = (out["high"] - out["low"]) / out["close"]
    out["body_norm"] = (out["close"] - out["open"]).abs() / out["close"]

    vol_ma = out["tick_volume"].rolling(20).mean()
    out["volume_spike"] = out["tick_volume"] / vol_ma.replace(0, np.nan)

    out = out.dropna().reset_index(drop=True)
    return out


def generate_binary_target(df: pd.DataFrame, horizon: int = 3, threshold: float = 0.0007) -> pd.Series:
    future_ret = df["close"].shift(-horizon) / df["close"] - 1.0
    target = (future_ret > threshold).astype(int)
    return target
