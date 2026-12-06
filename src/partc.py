"""Reusable helpers for the Part C segmentation and recommendation stages."""

from __future__ import annotations

import numpy as np
import pandas as pd


CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


def rank_restaurants(
    user_id: int,
    seen: set[int],
    score_lookup: dict[int, dict[int, float]],
    restaurant_means: dict[int, float],
    restaurant_ids: list[int],
    global_mean: float,
    k: int = 5,
) -> list[int]:
    """Rank unseen restaurants, falling back to the popularity mean."""
    candidates = set(restaurant_ids) - seen
    scores = score_lookup.get(int(user_id), {})
    ranked = sorted(
        candidates,
        key=lambda restaurant_id: (
            scores.get(int(restaurant_id),
                      restaurant_means.get(int(restaurant_id), global_mean)),
            restaurant_means.get(int(restaurant_id), global_mean),
        ),
        reverse=True,
    )
    return ranked[:k]


def precision_at_k(ranked: list[int], relevant: set[int], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    return len(set(ranked[:k]).intersection(relevant)) / k


def recall_at_k(ranked: list[int], relevant: set[int]) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked).intersection(relevant)) / len(relevant)
