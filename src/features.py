"""Shared feature-column definitions for the order intelligence pipelines."""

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
