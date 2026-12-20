"""Stage 2: fit cancellation risk and choose a fixed cost threshold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.partb import join_order_dimensions


SEED = 42


def join(train):
    restaurants = pd.read_csv(ROOT / "data/restaurants.csv")
    customers = pd.read_csv(ROOT / "data/customers.csv")
    frame = join_order_dimensions(train, restaurants, customers)
    return frame.rename(columns={
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
        "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share",
        "late_night_share": "customer_late_night_share",
    })


def cost_per_1000(y_true, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return (120 * fn + 15 * fp) / len(y_true) * 1000, precision_recall(tp, fp, fn), (tn, fp, fn, tp)


def precision_recall(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def main() -> None:
    train = join(pd.read_csv(ROOT / "data/train_imputed.csv"))
    test = join(pd.read_csv(ROOT / "data/test_imputed.csv"))
    pipeline = joblib.load(ROOT / "models/cancellation_model.joblib")
    features = list(pipeline.named_steps["preprocessor"].feature_names_in_)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipeline, train[features], train["cancelled"], cv=folds, method="predict_proba")[:, 1]
    thresholds = np.arange(0.05, 0.951, 0.01)
    costs = [cost_per_1000(train["cancelled"], oof, t)[0] for t in thresholds]
    threshold = float(thresholds[int(np.argmin(costs))])
    pipeline.fit(train[features], train["cancelled"])
    joblib.dump(pipeline, ROOT / "models/cancel_pipeline.joblib")
    (ROOT / "models/cancel_threshold.json").write_text(
        json.dumps({
            "threshold": threshold,
            "cost_rule": "120*FN + 15*FP per order, INR per 1000",
            "threshold_selection": "minimum out-of-fold training cost",
            "test_used_for_selection": False,
        }, indent=2),
        encoding="utf-8",
    )
    test_probability = pipeline.predict_proba(test[features])[:, 1]
    test_cost, test_pr, counts = cost_per_1000(test["cancelled"], test_probability, threshold)
    cost_05, pr_05, _ = cost_per_1000(test["cancelled"], test_probability, 0.5)
    positive_rate = float(test["cancelled"].mean())
    report = ROOT / "reports/partB_cancel_risk.md"
    report.write_text(
        "# Stage 2 — Cancellation-risk classifier\n\n"
        "## Framing\n"
        "The positive class is `cancelled == 1`. "
        f"Training positives={int(train['cancelled'].sum())}; test positives={int(test['cancelled'].sum())}. "
        "The never-cancelled dummy's test accuracy is "
        f"{float((test['cancelled'] == 0).mean()):.4f}; no-skill PR-AUC reference is {positive_rate:.4f}.\n"
        "Accuracy is misleading for a rare positive class, and ROC-AUC can hide poor precision-recall behavior "
        "under class imbalance.\n\n"
        "## Business-cost threshold\n"
        f"- Selected out-of-fold threshold: {threshold:.2f}\n"
        f"- Test cost at selected threshold: {test_cost:.2f} INR per 1,000 orders\n"
        f"- Test cost at 0.50: {cost_05:.2f} INR per 1,000 orders\n"
        f"- Test precision: {test_pr[0]:.4f}; recall: {test_pr[1]:.4f}\n"
        f"- Test TN/FP/FN/TP: {counts}\n\n"
        "Threshold selection used 5-fold stratified out-of-fold training probabilities only; the test set was "
        "used only for final reporting. False negatives cost INR 120 and false positives INR 15.\n",
        encoding="utf-8",
    )
    print(f"Cancellation threshold={threshold:.2f} test_cost_per_1000={test_cost:.2f}")


if __name__ == "__main__":
    main()
