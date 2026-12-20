"""Shared feature engineering for the order intelligence pipelines."""

from pathlib import Path

import numpy as np
import pandas as PathPandas


ROOT = Path(__file__).resolve().parents[1]


def build_features(df, freq_counts):
    """Join restaurant dimensions and create time, frequency, interaction and bin features."""
    frame = df.copy()
    restaurants = PathPandas.read_csv(ROOT / "data/restaurants.csv")
    if "rating" not in frame.columns:
        frame = frame.merge(
            restaurants.rename(columns={
                "rating": "restaurant_rating",
                "avg_prep_min": "restaurant_avg_prep_min",
                "price_tier": "restaurant_price_tier",
                "cuisine": "restaurant_cuisine",
            }),
            on="restaurant_id",
            how="left",
        )
    ts = PathPandas.to_datetime(frame["order_ts"], format="mixed", errors="coerce")
    frame["hour"] = ts.dt.hour
    frame["peak_hour"] = frame["hour"].between(19, 21).astype(int)
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"].fillna(0) / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"].fillna(0) / 24)
    frame["restaurant_freq"] = frame["restaurant_id"].map(freq_counts).fillna(0)
    rain = frame["weather"].astype(str).str.lower().isin(["rain", "heavy_rain"]).astype(int)
    frame["distance_x_rain"] = frame["distance_km"] * rain
    frame["distance_band"] = PathPandas.cut(
        frame["distance_km"], bins=[-np.inf, 3, 7, np.inf], labels=["short", "medium", "long"]
    ).astype(str)
    return frame

DELIVERY_FEATURES = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

CANCELLATION_FEATURES = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "order_value_inr",
]
