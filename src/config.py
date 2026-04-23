from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class MT5Config:
    login: int
    password: str
    server: str
    terminal_path: str | None = None


@dataclass
class TradingConfig:
    symbol: str = "XAUUSD"
    timeframe: str = "M5"
    fixed_lot: float = 0.10
    max_positions: int = 1
    magic_number: int = 26042026
    deviation: int = 20


@dataclass
class RiskConfig:
    atr_period: int = 14
    atr_sl_multiplier: float = 1.8
    atr_tp_multiplier: float = 2.6
    min_stop_points: int = 200


@dataclass
class SignalConfig:
    xgb_threshold_buy: float = 0.58
    xgb_threshold_sell: float = 0.42
    lstm_threshold_buy: float = 0.57
    lstm_threshold_sell: float = 0.43
    sentiment_abs_filter: float = 0.12
    anomaly_max_score: float = 0.60


@dataclass
class DataConfig:
    bars_for_signal: int = 400
    bars_for_training: int = 4000
    poll_seconds: int = 20


@dataclass
class ModelConfig:
    xgb_model_path: str = "models/xgb_model.json"
    lstm_model_path: str = "models/lstm_model.keras"
    scaler_path: str = "models/scaler.pkl"
    anomaly_model_path: str = "models/anomaly.pkl"
    sequence_length: int = 20


@dataclass
class BotConfig:
    mt5: MT5Config
    trading: TradingConfig
    risk: RiskConfig
    signal: SignalConfig
    data: DataConfig
    model: ModelConfig

    @staticmethod
    def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(base)
        for key, value in extra.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = BotConfig._deep_merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BotConfig":
        defaults: Dict[str, Any] = {
            "trading": TradingConfig().__dict__,
            "risk": RiskConfig().__dict__,
            "signal": SignalConfig().__dict__,
            "data": DataConfig().__dict__,
            "model": ModelConfig().__dict__,
        }

        raw = yaml.safe_load(Path(path).read_text())
        if raw is None:
            raise ValueError("Configuration file is empty.")

        if "mt5" not in raw:
            raise ValueError("Missing required section: mt5")

        merged = cls._deep_merge(defaults, raw)

        return cls(
            mt5=MT5Config(**merged["mt5"]),
            trading=TradingConfig(**merged["trading"]),
            risk=RiskConfig(**merged["risk"]),
            signal=SignalConfig(**merged["signal"]),
            data=DataConfig(**merged["data"]),
            model=ModelConfig(**merged["model"]),
        )
