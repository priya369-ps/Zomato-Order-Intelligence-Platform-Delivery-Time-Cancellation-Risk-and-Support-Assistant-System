"""Serving, monitoring, and responsible-AI utilities for Part E."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from src.partd import SupportAssistant


DELIVERY_NUMERIC = [
    "items", "order_value_inr", "distance_km", "prep_time_min",
    "rider_load", "promo_used", "restaurant_rating",
    "restaurant_avg_prep_min", "restaurant_price_tier",
    "customer_monthly_orders", "customer_avg_order_value_inr",
    "customer_promo_share", "customer_late_night_share",
]
DELIVERY_CATEGORICAL = ["city", "weather", "payment_mode", "cuisine"]
ANOMALY_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """Loads versioned model artifacts and exposes consistent prediction methods."""

    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root).resolve()
        self.models_dir = self.root / "models"
        self._delivery = None
        self._cancellation = None
        self._anomaly = None
        self._recommender = None
        self._support_assistant = None
        self._restaurants = None
        self._customers = None

    def _load(self, name: str, filename: str):
        path = self.models_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing model artifact: {path}. Run the Part B/C/D training scripts first."
            )
        return joblib.load(path)

    @property
    def delivery(self):
        if self._delivery is None:
            self._delivery = self._load("delivery", "delivery_model.joblib")
        return self._delivery

    @property
    def cancellation(self):
        if self._cancellation is None:
            self._cancellation = self._load("cancellation", "cancellation_model.joblib")
        return self._cancellation

    @property
    def anomaly(self):
        if self._anomaly is None:
            self._anomaly = self._load("anomaly", "anomaly_detector.joblib")
        return self._anomaly

    @property
    def recommender(self):
        if self._recommender is None:
            self._recommender = self._load("recommender", "recommender.joblib")
        return self._recommender

    @property
    def support_assistant(self) -> SupportAssistant:
        if self._support_assistant is None:
            classifier = self._load(
                "support_classifier", "support_ticket_classifier.joblib"
            )
            retriever = self._load("support_retriever", "support_retriever.joblib")
            self._support_assistant = SupportAssistant(classifier, retriever)
        return self._support_assistant

    def _dimensions(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._restaurants is None:
            self._restaurants = pd.read_csv(self.root / "data" / "restaurants.csv")
            self._customers = pd.read_csv(self.root / "data" / "customers.csv")
        return self._restaurants, self._customers

    def prepare_orders(self, payload: dict | list[dict] | pd.DataFrame) -> pd.DataFrame:
        if isinstance(payload, pd.DataFrame):
            frame = payload.copy()
        elif isinstance(payload, list):
            frame = pd.DataFrame(payload)
        elif isinstance(payload, dict):
            frame = pd.DataFrame([payload])
        else:
            raise TypeError("Payload must be an order object, a list, or a DataFrame")

        restaurants, customers = self._dimensions()
        frame = frame.merge(restaurants, on="restaurant_id", how="left")
        customer_columns = customers.drop(columns=["city"], errors="ignore")
        frame = frame.merge(customer_columns, on="customer_id", how="left")
        rename_pairs = {
            "rating": "restaurant_rating",
            "avg_prep_min": "restaurant_avg_prep_min",
            "price_tier": "restaurant_price_tier",
            "monthly_orders": "customer_monthly_orders",
            "avg_order_value_inr": "customer_avg_order_value_inr",
            "promo_share": "customer_promo_share",
            "late_night_share": "customer_late_night_share",
        }
        for source, target in rename_pairs.items():
            if target in frame.columns:
                frame = frame.drop(columns=[source], errors="ignore")
            else:
                frame = frame.rename(columns={source: target})

        defaults = {
            "items": 1.0, "order_value_inr": 500.0, "distance_km": 3.0,
            "prep_time_min": 20.0, "rider_load": 1.0, "promo_used": 0,
            "restaurant_rating": 4.0, "restaurant_avg_prep_min": 20.0,
            "restaurant_price_tier": 2.0, "customer_monthly_orders": 5.0,
            "customer_avg_order_value_inr": 500.0,
            "customer_promo_share": 0.0, "customer_late_night_share": 0.0,
            "city": "Bengaluru", "weather": "clear", "payment_mode": "upi",
            "cuisine": "Indian",
        }
        for column, value in defaults.items():
            if column not in frame:
                frame[column] = value
            else:
                frame[column] = frame[column].fillna(value)
        return frame

    def predict_delivery(self, payload: dict | list[dict] | pd.DataFrame) -> list[float]:
        frame = self.prepare_orders(payload)
        values = self.delivery.predict(frame[DELIVERY_NUMERIC + DELIVERY_CATEGORICAL])
        return [float(max(0.0, value)) for value in values]

    def predict_cancellation(
        self,
        payload: dict | list[dict] | pd.DataFrame,
    ) -> list[dict[str, float | int]]:
        frame = self.prepare_orders(payload)
        probabilities = self.cancellation.predict_proba(
            frame[DELIVERY_NUMERIC + DELIVERY_CATEGORICAL]
        )[:, 1]
        return [
            {
                "probability": float(probability),
                "risk": "high" if probability >= 0.70 else "medium" if probability >= 0.40 else "low",
            }
            for probability in probabilities
        ]

    def predict_anomaly(
        self,
        payload: dict | list[dict] | pd.DataFrame,
    ) -> list[dict[str, float | int]]:
        frame = self.prepare_orders(payload)
        predictions = self.anomaly.predict(frame[ANOMALY_FEATURES])
        scores = -self.anomaly.score_samples(frame[ANOMALY_FEATURES])
        return [
            {"is_anomaly": int(value == -1), "anomaly_score": float(score)}
            for value, score in zip(predictions, scores)
        ]

    def recommend(self, user_id: int, k: int = 5) -> list[int]:
        artifact = self.recommender
        seen = set()
        interactions_path = self.root / "data" / "interactions.csv"
        if interactions_path.exists():
            interactions = pd.read_csv(interactions_path)
            seen = set(
                interactions.loc[
                    interactions["user_id"] == int(user_id), "restaurant_id"
                ].astype(int)
            )
        scores = artifact["scores"].get(int(user_id), {})
        restaurant_ids = artifact.get(
            "restaurant_ids", sorted(set(range(1, 81)))
        )
        global_mean = float(artifact["global_mean"])
        restaurant_means = artifact["restaurant_means"]
        ranked = sorted(
            set(map(int, restaurant_ids)) - seen,
            key=lambda restaurant_id: (
                float(scores.get(restaurant_id,
                                 restaurant_means.get(restaurant_id, global_mean))),
                float(restaurant_means.get(restaurant_id, global_mean)),
            ),
            reverse=True,
        )
        return [int(value) for value in ranked[: max(0, int(k))]]

    def answer_support(self, query: str) -> dict:
        return self.support_assistant.answer(query)

    def health(self) -> dict:
        return {
            "status": "ok",
            "artifacts": {
                name: {
                    "available": (self.models_dir / filename).exists(),
                    "sha256": _sha256(self.models_dir / filename)
                    if (self.models_dir / filename).exists()
                    else None,
                }
                for name, filename in {
                    "delivery": "delivery_model.joblib",
                    "cancellation": "cancellation_model.joblib",
                    "anomaly": "anomaly_detector.joblib",
                    "recommender": "recommender.joblib",
                    "support_classifier": "support_ticket_classifier.joblib",
                    "support_retriever": "support_retriever.joblib",
                }.items()
            },
        }


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> float:
    """Compute PSI for numeric or categorical feature distributions."""
    reference = reference.dropna()
    current = current.dropna()
    if reference.empty or current.empty:
        return 0.0

    if pd.api.types.is_numeric_dtype(reference):
        quantiles = np.linspace(0, 1, bins + 1)
        try:
            edges = np.unique(reference.quantile(quantiles).to_numpy())
        except Exception:
            edges = np.unique(reference.to_numpy())
        if len(edges) < 2:
            return 0.0
        ref_counts, _ = np.histogram(reference, bins=np.r_[edges, np.inf])
        cur_counts, _ = np.histogram(current, bins=np.r_[edges, np.inf])
    else:
        categories = sorted(set(reference.astype(str)) | set(current.astype(str)))
        ref_counts = reference.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy()
        cur_counts = current.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy()

    ref_share = np.asarray(ref_counts, dtype=float) / max(float(ref_counts.sum()), 1.0)
    cur_share = np.asarray(cur_counts, dtype=float) / max(float(cur_counts.sum()), 1.0)
    ref_share = np.clip(ref_share, 1e-6, None)
    cur_share = np.clip(cur_share, 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def monitor_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: Iterable[str],
    psi_threshold: float = 0.25,
) -> dict:
    rows = []
    alert = False
    for feature in features:
        if feature not in reference or feature not in current:
            continue
        psi = population_stability_index(reference[feature], current[feature])
        drifted = psi >= psi_threshold
        alert = alert or drifted
        rows.append({"feature": feature, "psi": psi, "drifted": drifted})
    return {
        "threshold": psi_threshold,
        "alert": alert,
        "features": rows,
    }


def cancellation_fairness_report(
    test: pd.DataFrame,
    predicted_probability: np.ndarray,
) -> dict:
    """Report cancellation-risk error rates across the city slice; never block inference."""
    if "city" not in test or "cancelled" not in test:
        return {"applicable": False, "reason": "city and cancelled columns required"}

    from sklearn.metrics import roc_auc_score

    rows = []
    for city, group in test.groupby("city"):
        if len(group) < 2 or group["cancelled"].nunique() < 2:
            continue
        indices = group.index
        positions = test.index.get_indexer(indices)
        positions = positions[positions >= 0]
        if not len(positions):
            continue
        y_true = test.iloc[positions]["cancelled"].to_numpy()
        y_prob = predicted_probability[positions]
        y_pred = (y_prob >= 0.5).astype(int)
        false_positive = float(
            np.mean(y_pred[(y_true == 0)] == 1)
        ) if np.any(y_true == 0) else 0.0
        false_negative = float(
            np.mean(y_pred[(y_true == 1)] == 0)
        ) if np.any(y_true == 1) else 0.0
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            auc = None
        rows.append({
            "city": str(city),
            "count": int(len(group)),
            "roc_auc": auc,
            "false_positive_rate": false_positive,
            "false_negative_rate": false_negative,
        })

    max_fpr = max((row["false_positive_rate"] for row in rows), default=0.0)
    min_fpr = min((row["false_positive_rate"] for row in rows), default=0.0)
    return {
        "applicable": bool(rows),
        "slices": rows,
        "false_positive_rate_spread": float(max_fpr - min_fpr),
    }
