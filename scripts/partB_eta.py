"""Stage 1: train and save the ETA pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import build_features


SEED = 42


def main() -> None:
    train = pd.read_csv(ROOT / "data/train_imputed.csv")
    test = pd.read_csv(ROOT / "data/test_imputed.csv")
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    numeric = [
        "distance_km", "prep_time_min", "rider_load", "promo_used",
        "restaurant_rating", "restaurant_avg_prep_min", "restaurant_price_tier",
        "hour", "peak_hour", "hour_sin", "hour_cos", "restaurant_freq", "distance_x_rain",
    ]
    categorical = ["weather", "payment_mode", "distance_band", "restaurant_cuisine"]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), categorical),
    ])
    pipeline = Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=10.0)),
    ])
    pipeline.fit(train, train["delivery_time_min"])
    prediction = pipeline.predict(test)
    baseline = np.repeat(train["delivery_time_min"].mean(), len(test))
    rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], prediction)))
    baseline_rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], baseline)))
    improvement = 1 - rmse / baseline_rmse
    joblib.dump(pipeline, ROOT / "models/eta_pipeline.joblib")
    digest = hashlib.sha256((ROOT / "models/eta_pipeline.joblib").read_bytes()).hexdigest()
    report = ROOT / "reports/partB_eta_model.md"
    report.write_text(
        "# Stage 1 — ETA regression\n\n"
        "## Problem framing\n"
        "The target is `delivery_time_min`; this is a supervised regression problem. "
        "The success metric is RMSE in minutes. The baseline predicts the training-set mean for every order.\n\n"
        "## Test result\n"
        f"- Baseline RMSE: {baseline_rmse:.4f} minutes\n"
        f"- Ridge RMSE: {rmse:.4f} minutes\n"
        f"- Relative improvement: {improvement:.2%}\n"
        f"- Success criterion met (at least 30% improvement): {'yes' if improvement >= 0.30 else 'no'}\n\n"
        "## Feature and leakage register\n"
        "`build_features` joins restaurants, extracts hour and peak-hour features, creates cyclical hour "
        "encoding, frequency encodes restaurants once from training counts, and adds rain/distance and "
        "distance-band features. Restaurant frequency counts are passed inside the saved pipeline and are "
        "computed on training data only. `refund_issued`, `cancelled`, identifiers and timestamps are not targets.\n\n"
        "## Saved artifact\n"
        f"- SHA-256: `{digest}`\n"
        "- Selection and final test reporting use the fixed Part A split; test rows are not used for choices.\n",
        encoding="utf-8",
    )
    print(f"ETA RMSE={rmse:.4f} baseline={baseline_rmse:.4f} improvement={improvement:.2%}")


if __name__ == "__main__":
    main()
