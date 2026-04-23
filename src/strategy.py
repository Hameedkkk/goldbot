from __future__ import annotations

from dataclasses import dataclass

from .config import BotConfig
from .models_engine import SignalPrediction


@dataclass
class Decision:
    should_trade: bool
    side: str | None
    reason: str


class DecisionEngine:
    def __init__(self, config: BotConfig) -> None:
        self.cfg = config

    def make_decision(
        self,
        latest_row,
        prediction: SignalPrediction,
        sentiment_score: float,
        anomaly_score: float,
    ) -> Decision:
        if anomaly_score > self.cfg.signal.anomaly_max_score:
            return Decision(False, None, f"Blocked by anomaly filter ({anomaly_score:.2f})")

        ema_trend = float(latest_row["ema_trend"])
        side = "buy" if ema_trend >= 0 else "sell"

        if side == "buy":
            if prediction.xgb_buy_prob < self.cfg.signal.xgb_threshold_buy:
                return Decision(False, None, f"XGBoost buy prob too low ({prediction.xgb_buy_prob:.2f})")
            if prediction.lstm_buy_prob < self.cfg.signal.lstm_threshold_buy:
                return Decision(False, None, f"LSTM buy prob too low ({prediction.lstm_buy_prob:.2f})")
            if sentiment_score < -self.cfg.signal.sentiment_abs_filter:
                return Decision(False, None, f"Negative sentiment blocks buy ({sentiment_score:.2f})")

        if side == "sell":
            sell_xgb_prob = 1.0 - prediction.xgb_buy_prob
            sell_lstm_prob = 1.0 - prediction.lstm_buy_prob
            if sell_xgb_prob < (1.0 - self.cfg.signal.xgb_threshold_sell):
                return Decision(False, None, f"XGBoost sell prob too low ({sell_xgb_prob:.2f})")
            if sell_lstm_prob < (1.0 - self.cfg.signal.lstm_threshold_sell):
                return Decision(False, None, f"LSTM sell prob too low ({sell_lstm_prob:.2f})")
            if sentiment_score > self.cfg.signal.sentiment_abs_filter:
                return Decision(False, None, f"Positive sentiment blocks sell ({sentiment_score:.2f})")

        return Decision(True, side, "All filters passed")

    def compute_atr_sl_tp(self, side: str, entry_price: float, atr: float, point: float) -> tuple[float, float]:
        min_dist = self.cfg.risk.min_stop_points * point
        sl_dist = max(atr * self.cfg.risk.atr_sl_multiplier, min_dist)
        tp_dist = max(atr * self.cfg.risk.atr_tp_multiplier, min_dist)

        if side == "buy":
            sl = entry_price - sl_dist
            tp = entry_price + tp_dist
        else:
            sl = entry_price + sl_dist
            tp = entry_price - tp_dist

        return sl, tp
