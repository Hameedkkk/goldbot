from __future__ import annotations

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


class AnomalyDetector:
    def __init__(self) -> None:
        self.model = IsolationForest(
            n_estimators=250,
            contamination=0.08,
            random_state=42,
        )
        self.is_fitted = False

    def fit(self, x: np.ndarray) -> None:
        self.model.fit(x)
        self.is_fitted = True

    def score(self, row: np.ndarray) -> float:
        if not self.is_fitted:
            return 0.0
        # Higher score means more likely anomaly in this convention.
        raw = float(self.model.decision_function(row.reshape(1, -1))[0])
        normalized = 1.0 - (raw + 0.5)
        return max(0.0, min(1.0, normalized))

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "is_fitted": self.is_fitted}, path)

    @classmethod
    def load(cls, path: str) -> "AnomalyDetector":
        data = joblib.load(path)
        obj = cls()
        obj.model = data["model"]
        obj.is_fitted = data["is_fitted"]
        return obj
