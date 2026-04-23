from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from .anomaly import AnomalyDetector
from .config import BotConfig
from .features import build_features, generate_binary_target
from .models_engine import FEATURE_COLUMNS, ModelStack
from .mt5_client import MT5Client
from .sentiment import GoldSentimentFilter
from .strategy import DecisionEngine


def setup_logger() -> None:
    Path("logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler("logs/bot.log"),
            logging.StreamHandler(),
        ],
    )


def train_models(cfg: BotConfig, client: MT5Client, epochs: int) -> tuple[ModelStack, AnomalyDetector]:
    logging.info("Loading training bars...")
    raw = client.copy_rates(cfg.data.bars_for_training)
    feat = build_features(raw, atr_period=cfg.risk.atr_period)
    target = generate_binary_target(feat)

    usable = feat.iloc[:-3].copy()
    target = target.iloc[:-3]

    model_stack = ModelStack(cfg.model)
    model_stack.train(usable, target, epochs=epochs)
    model_stack.save()

    detector = AnomalyDetector()
    detector.fit(usable[FEATURE_COLUMNS].values)
    detector.save(cfg.model.anomaly_model_path)

    logging.info("Models trained and saved.")
    return model_stack, detector


def run_live(cfg: BotConfig, client: MT5Client, model_stack: ModelStack, detector: AnomalyDetector) -> None:
    sentiment = GoldSentimentFilter()
    decision_engine = DecisionEngine(cfg)
    last_bar_time = None

    logging.info("Starting live loop on %s (%s)", cfg.trading.symbol, cfg.trading.timeframe)

    while True:
        try:
            raw = client.copy_rates(cfg.data.bars_for_signal)
            latest_time = int(raw.iloc[-1]["time"])
            if latest_time == last_bar_time:
                time.sleep(cfg.data.poll_seconds)
                continue
            last_bar_time = latest_time

            feat = build_features(raw, atr_period=cfg.risk.atr_period)
            latest = feat.iloc[-1]

            prediction = model_stack.predict_latest(feat)
            sentiment_snapshot = sentiment.score()
            anomaly_score = detector.score(feat[FEATURE_COLUMNS].iloc[-1].values)

            decision = decision_engine.make_decision(
                latest_row=latest,
                prediction=prediction,
                sentiment_score=sentiment_snapshot.score,
                anomaly_score=anomaly_score,
            )

            if not decision.should_trade:
                logging.info("No trade: %s", decision.reason)
                time.sleep(cfg.data.poll_seconds)
                continue

            if client.open_positions_count() >= cfg.trading.max_positions:
                logging.info("No trade: max positions reached")
                time.sleep(cfg.data.poll_seconds)
                continue

            tick = client.current_tick()
            entry_price = tick.ask if decision.side == "buy" else tick.bid
            atr_value = float(latest["atr"])
            point = client.symbol_point()

            sl, tp = decision_engine.compute_atr_sl_tp(decision.side, entry_price, atr_value, point)
            result = client.place_market_order(
                side=decision.side,
                lot=cfg.trading.fixed_lot,
                sl=sl,
                tp=tp,
                comment=(
                    f"XGB={prediction.xgb_buy_prob:.2f} "
                    f"LSTM={prediction.lstm_buy_prob:.2f} "
                    f"S={sentiment_snapshot.score:.2f} "
                    f"A={anomaly_score:.2f}"
                ),
            )
            logging.info("Order placed: %s", result)

        except Exception as exc:
            logging.exception("Loop error: %s", exc)

        time.sleep(cfg.data.poll_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automatic XAUUSD trader for MT5 using ML filters")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--mode", choices=["train", "live", "train-live"], default="train-live")
    parser.add_argument("--epochs", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    setup_logger()
    args = parse_args()
    cfg = BotConfig.from_yaml(args.config)

    client = MT5Client(cfg)
    client.connect()

    model_stack = None
    detector = None

    try:
        if args.mode in {"train", "train-live"}:
            model_stack, detector = train_models(cfg, client, epochs=args.epochs)

        if args.mode == "live":
            model_stack = ModelStack.load(cfg.model)
            detector = AnomalyDetector.load(cfg.model.anomaly_model_path)

        if args.mode in {"live", "train-live"}:
            if model_stack is None or detector is None:
                raise RuntimeError("Model artifacts are not available")
            run_live(cfg, client, model_stack, detector)

    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
