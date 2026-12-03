"""Cleaning and train-only preparation for raw order data."""

import numpy as np
import pandas as pd


MISSING_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITY_NAMES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_NAMES = ["clear", "rain", "heavy_rain"]


def _missing_count(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLUMNS].isna().sum().sum())


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the four required cleaning steps and attach their audit counts."""
    data = df.copy()
    log = [
        {"step": "Raw input", "rows": len(data), "missing_cells": _missing_count(data)}
    ]

    data = data.drop_duplicates(keep="first").copy()
    log.append(
        {"step": "1. Remove exact duplicates", "rows": len(data), "missing_cells": _missing_count(data)}
    )

    string_columns = data.select_dtypes(include=["object", "string"]).columns
    for column in string_columns:
        data[column] = data[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    data["city"] = data["city"].str.title().replace({"Bangalore": "Bengaluru"})
    data["weather"] = data["weather"].replace("NA", np.nan)
    log.append(
        {"step": "2. Standardise strings", "rows": len(data), "missing_cells": _missing_count(data)}
    )

    value_text = data["order_value_inr"].astype("string").str.replace(
        r"^\s*INR\s*", "", case=False, regex=True
    )
    data["order_value_inr"] = pd.to_numeric(
        value_text.str.replace(",", "", regex=False), errors="raise"
    ).astype(float)

    timestamps = data["order_ts"].astype("string").str.strip()
    year_first = timestamps.str.match(r"^\d{4}-\d{2}-\d{2} ")
    parsed = pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(
        timestamps.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed.loc[~year_first] = pd.to_datetime(
        timestamps.loc[~year_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    data["order_ts"] = parsed
    log.append(
        {"step": "3. Correct types", "rows": len(data), "missing_cells": _missing_count(data)}
    )

    impossible = (data["items"] == 0) | (data["distance_km"] < 0)
    data = data.loc[~impossible].copy()
    log.append(
        {"step": "4. Remove impossible values", "rows": len(data), "missing_cells": _missing_count(data)}
    )
    data.attrs["cleaning_log"] = log
    return data


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Flag, but retain, order values outside training-set IQR fences."""
    train_out = train.copy()
    test_out = test.copy()
    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower) | (train_out["order_value_inr"] > upper)
    ).astype("int8")
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower) | (test_out["order_value_inr"] > upper)
    ).astype("int8")
    return train_out, test_out, lower, upper


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute both splits using numeric medians and weather mode from training only."""
    train_out = train.copy()
    test_out = test.copy()
    medians = train_out.select_dtypes(include=[np.number]).median()
    train_out = train_out.fillna(medians)
    test_out = test_out.fillna(medians)
    weather_mode = train_out["weather"].mode(dropna=True)
    if weather_mode.empty:
        raise ValueError("Cannot impute weather: training set has no observed weather values")
    train_out["weather"] = train_out["weather"].fillna(weather_mode.iloc[0])
    test_out["weather"] = test_out["weather"].fillna(weather_mode.iloc[0])
    if train_out.isna().any().any() or test_out.isna().any().any():
        missing = {
            "train": int(train_out.isna().sum().sum()),
            "test": int(test_out.isna().sum().sum()),
        }
        raise AssertionError(f"Imputation left missing values: {missing}")
    return train_out, test_out
