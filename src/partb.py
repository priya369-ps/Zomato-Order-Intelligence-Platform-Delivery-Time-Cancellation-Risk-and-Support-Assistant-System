"""Reusable utilities for the Part B modelling stages."""

from __future__ import annotations

import numpy as np
import pandas as pd


def join_order_dimensions(
    orders: pd.DataFrame,
    restaurants: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Join order-side reference tables and remove the duplicate customer city."""
    customer_columns = customers.drop(columns=["city"], errors="ignore")
    return (
        orders.merge(restaurants, on="restaurant_id", how="left")
        .merge(customer_columns, on="customer_id", how="left")
    )


def precision_at_k(
    ranked_items: list[int],
    relevant_items: set[int],
    k: int = 5,
) -> float:
    """Return precision@k for one user."""
    if k <= 0:
        return 0.0
    return len(set(ranked_items[:k]).intersection(relevant_items)) / k


def recall_at_k(
    ranked_items: list[int],
    relevant_items: set[int],
    k: int = 5,
) -> float:
    """Return recall@k for one user."""
    if not relevant_items:
        return 0.0
    return len(set(ranked_items[:k]).intersection(relevant_items)) / len(relevant_items)
