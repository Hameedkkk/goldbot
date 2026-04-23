from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from xgboost import XGBClassifier

from .config import ModelConfig


FEATURE_COLUMNS = [
    "ret_1",
    "ret_3",
    "ret_5",
    "ema_trend",
    "ema_bias",
    "rsi_14",
    "atr",
    "range_norm",
    "body_norm",
    "volume_spike",
]


@dataclass
class SignalPrediction:
    xgb_buy_prob: float
    lstm_buy_prob: float


class ModelStack:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.scaler = StandardScaler()
        self.xgb = XGBClassifier(
            n_estimators=350,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
        self.lstm = self._build_lstm(len(FEATURE_COLUMNS), config.sequence_length)
        self.is_trained = False

    @staticmethod
    def _build_lstm(feature_count: int, sequence_length: int) -> Sequential:
        model = Sequential(
            [
                LSTM(32, input_shape=(sequence_length, feature_count), return_sequences=True),
                Dropout(0.2),
                LSTM(16),
                Dropout(0.2),
                Dense(8, activation="relu"),
                Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(optimizer=Adam(learning_rate=0.001), loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def _make_sequences(self, x_scaled: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seq_len = self.config.sequence_length
        x_seq = []
        y_seq = []
        for i in range(seq_len, len(x_scaled)):
            x_seq.append(x_scaled[i - seq_len : i])
            y_seq.append(y[i])
        return np.array(x_seq), np.array(y_seq)

    def train(self, features_df: pd.DataFrame, target: pd.Series, epochs: int = 8) -> None:
        train_df = features_df[FEATURE_COLUMNS].copy().dropna()
        aligned_target = target.loc[train_df.index].astype(int)

        split = int(len(train_df) * 0.8)
        x_train = train_df.iloc[:split]
        y_train = aligned_target.iloc[:split]

        self.xgb.fit(x_train.values, y_train.values)

        x_scaled = self.scaler.fit_transform(train_df.values)
        x_seq, y_seq = self._make_sequences(x_scaled, aligned_target.values)

        if len(x_seq) > 50:
            self.lstm.fit(
                x_seq,
                y_seq,
                epochs=epochs,
                batch_size=32,
                validation_split=0.2,
                verbose=0,
            )

        self.is_trained = True

    def predict_latest(self, features_df: pd.DataFrame) -> SignalPrediction:
        if not self.is_trained:
            return SignalPrediction(xgb_buy_prob=0.5, lstm_buy_prob=0.5)

        x = features_df[FEATURE_COLUMNS].dropna()
        if len(x) < self.config.sequence_length + 1:
            return SignalPrediction(xgb_buy_prob=0.5, lstm_buy_prob=0.5)

        latest_row = x.iloc[[-1]].values
        xgb_prob = float(self.xgb.predict_proba(latest_row)[0][1])

        x_scaled = self.scaler.transform(x.values)
        seq = x_scaled[-self.config.sequence_length :]
        seq = np.expand_dims(seq, axis=0)
        lstm_prob = float(self.lstm.predict(seq, verbose=0)[0][0])

        return SignalPrediction(xgb_buy_prob=xgb_prob, lstm_buy_prob=lstm_prob)

    def save(self) -> None:
        Path(self.config.xgb_model_path).parent.mkdir(parents=True, exist_ok=True)
        self.xgb.save_model(self.config.xgb_model_path)
        self.lstm.save(self.config.lstm_model_path)
        joblib.dump(self.scaler, self.config.scaler_path)
        joblib.dump({"is_trained": self.is_trained}, "models/state.pkl")

    @classmethod
    def load(cls, config: ModelConfig) -> "ModelStack":
        obj = cls(config)
        obj.xgb.load_model(config.xgb_model_path)
        obj.lstm = load_model(config.lstm_model_path)
        obj.scaler = joblib.load(config.scaler_path)

        state_path = Path("models/state.pkl")
        if state_path.exists():
            obj.is_trained = bool(joblib.load(state_path).get("is_trained", True))
        else:
            obj.is_trained = True
        return obj
