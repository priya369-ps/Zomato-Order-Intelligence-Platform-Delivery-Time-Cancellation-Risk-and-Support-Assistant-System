"""Detailed cancellation Stage 2 audit required by the capstone rubric."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.partb import join_order_dimensions

SEED = 42


def join(frame: pd.DataFrame) -> pd.DataFrame:
    restaurants = pd.read_csv(ROOT / "data/restaurants.csv")
    customers = pd.read_csv(ROOT / "data/customers.csv")
    frame = join_order_dimensions(frame, restaurants, customers)
    return frame.rename(columns={
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
        "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share",
        "late_night_share": "customer_late_night_share",
    })


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    train = join(pd.read_csv(ROOT / "data/train_imputed.csv"))
    test = join(pd.read_csv(ROOT / "data/test_imputed.csv"))
    pipeline = joblib.load(ROOT / "models/cancellation_model.joblib")
    features = list(pipeline.named_steps["preprocessor"].feature_names_in_)
    preprocessor = pipeline.named_steps["preprocessor"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    approaches = {
        "logistic default": LogisticRegression(max_iter=1000, random_state=SEED),
        "logistic balanced": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "logistic SMOTE": ("smote", LogisticRegression(max_iter=1000, random_state=SEED)),
        "random forest balanced": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                          class_weight="balanced", n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                 scale_pos_weight=(train.cancelled == 0).sum() / max((train.cancelled == 1).sum(), 1),
                                 eval_metric="logloss", random_state=SEED),
    }
    rows = []
    oof_probabilities = {}
    for name, estimator in approaches.items():
        if isinstance(estimator, tuple):
            model = ImbPipeline([("preprocessor", preprocessor), ("smote", SMOTE(random_state=SEED)),
                                 ("model", estimator[1])])
        else:
            from sklearn.pipeline import Pipeline
            model = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

        scoring = {
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": make_scorer(recall_score, zero_division=0),
            "f1": make_scorer(f1_score, zero_division=0),
            "pr_auc": "average_precision",
            "roc_auc": "roc_auc",
        }
        scores = cross_validate(model, train[features], train.cancelled, cv=cv, scoring=scoring, n_jobs=-1)
        probabilities = cross_val_predict(
            model, train[features], train.cancelled, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_probabilities[name] = probabilities
        rows.append([
            name,
            scores["test_precision"].mean(),
            scores["test_recall"].mean(),
            scores["test_f1"].mean(),
            scores["test_pr_auc"].mean(),
            scores["test_roc_auc"].mean(),
            scores["test_pr_auc"].std(),
        ])

    best_name = max(rows, key=lambda r: r[4])[0]
    best_spec = approaches[best_name]
    if isinstance(best_spec, tuple):
        best_model = ImbPipeline([("preprocessor", preprocessor), ("smote", SMOTE(random_state=SEED)),
                                  ("model", best_spec[1])])
    else:
        from sklearn.pipeline import Pipeline
        best_model = Pipeline([("preprocessor", preprocessor), ("model", best_spec)])
    best_model.fit(train[features], train.cancelled)

    thresholds = np.arange(0.05, 0.951, 0.01)
    oof = oof_probabilities[best_name]
    costs = []
    for threshold in thresholds:
        pred = (oof >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(train.cancelled, pred).ravel()
        costs.append((120 * fn + 15 * fp) / len(train) * 1000)
    threshold = float(thresholds[int(np.argmin(costs))])

    test_probability = best_model.predict_proba(test[features])[:, 1]
    test_cost_rows = []
    for label, selected in [("selected", threshold), ("0.50", 0.5)]:
        pred = (test_probability >= selected).astype(int)
        tn, fp, fn, tp = confusion_matrix(test.cancelled, pred).ravel()
        cost = (120 * fn + 15 * fp) / len(test) * 1000
        test_cost_rows.append([label, selected, cost, precision_score(test.cancelled, pred, zero_division=0),
                               recall_score(test.cancelled, pred, zero_division=0), tn, fp, fn, tp])

    # Unpruned and pruned trees on transformed features.
    x_train = preprocessor.fit_transform(train[features])
    x_test = preprocessor.transform(test[features])
    if hasattr(x_train, "toarray"):
        x_train, x_test = x_train.toarray(), x_test.toarray()
    tree = DecisionTreeClassifier(random_state=SEED)
    pruned = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=SEED)
    tree.fit(x_train, train.cancelled)
    pruned.fit(x_train, train.cancelled)
    root_counts = np.bincount(train.cancelled)
    root_gini_hand = 1 - np.sum((root_counts / root_counts.sum()) ** 2)
    root_gini_library = float(tree.tree_.impurity[0])
    assert abs(root_gini_hand - root_gini_library) <= 1e-9

    # Fit XGBoost for the required SHAP tree explanation even if another approach
    # wins cross-validation.
    from sklearn.pipeline import Pipeline
    xgb_pipeline = Pipeline([("preprocessor", preprocessor), ("model", XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        scale_pos_weight=(train.cancelled == 0).sum() / max((train.cancelled == 1).sum(), 1),
        eval_metric="logloss", random_state=SEED,
    ))])
    xgb_pipeline.fit(train[features], train.cancelled)
    xgb_model = xgb_pipeline.named_steps["model"]
    xgb_test = xgb_pipeline.named_steps["preprocessor"].transform(test[features])
    if hasattr(xgb_test, "toarray"):
        xgb_test = xgb_test.toarray()
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = np.asarray(explainer.shap_values(xgb_test))
    expected = np.asarray(explainer.expected_value).reshape(-1)[0]
    raw_margin = xgb_model.predict(xgb_test, output_margin=True)
    assert np.max(np.abs(expected + shap_values.sum(axis=1) - raw_margin)) <= 1e-4
    feature_names = list(xgb_pipeline.named_steps["preprocessor"].get_feature_names_out())
    mean_abs = np.abs(shap_values).mean(axis=0)
    top5_idx = np.argsort(mean_abs)[-5:][::-1]
    probabilities = xgb_pipeline.predict_proba(test[features])[:, 1]
    three_idx = [int(np.argmax(probabilities)),
                 int(np.argsort(probabilities)[len(probabilities) // 2]),
                 int(np.argmin(probabilities))]

    joblib.dump(best_model, ROOT / "models/cancel_pipeline.joblib")
    (ROOT / "models/cancel_threshold.json").write_text(json.dumps({
        "threshold": threshold,
        "cost_rule": "120*FN + 15*FP per order, INR per 1000",
        "threshold_selection": "minimum 0.05-0.95 out-of-fold training cost",
        "test_used_for_selection": False,
        "selected_approach": best_name,
    }, indent=2), encoding="utf-8")

    report_path = ROOT / "reports/partB_cancel_risk.md"
    existing = report_path.read_text(encoding="utf-8").split("\n\n## Detailed Stage 2 audit")[0]
    detail = [
        "\n\n## Detailed Stage 2 audit",
        "",
        "Dummy accuracy and no-skill PR-AUC:",
        f"- Never-cancelled dummy test accuracy: {(test.cancelled == 0).mean():.4f}",
        f"- No-skill PR-AUC reference: {test.cancelled.mean():.4f}",
        "",
        "Five approaches (stratified 5-fold CV, shuffle=True, random_state=42):",
        markdown_table(
            ["Approach", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "PR-AUC fold SD"],
            [[r[0], *(f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r[1:])] for r in rows],
        ),
        f"\nSelected by mean CV PR-AUC: **{best_name}**.",
        "",
        "Out-of-fold threshold and test cost:",
        markdown_table(["Threshold", "Selected threshold", "Cost / 1000", "Precision", "Recall", "TN", "FP", "FN", "TP"], test_cost_rows),
        "",
        f"Root Gini hand-computed={root_gini_hand:.12f}; library={root_gini_library:.12f}; "
        f"difference={abs(root_gini_hand-root_gini_library):.3e}.",
        "",
        "Pruned and unpruned decision-tree PR-AUC:",
        markdown_table(
            ["Tree", "Train PR-AUC", "Test PR-AUC"],
            [
                ["Unpruned", average_precision_score(train.cancelled, tree.predict_proba(x_train)[:, 1]),
                 average_precision_score(test.cancelled, tree.predict_proba(x_test)[:, 1])],
                ["Pruned", average_precision_score(train.cancelled, pruned.predict_proba(x_train)[:, 1]),
                 average_precision_score(test.cancelled, pruned.predict_proba(x_test)[:, 1])],
            ],
        ),
        "",
        "XGBoost SHAP global top five:",
        markdown_table(
            ["Feature", "Mean absolute SHAP"],
            [[feature_names[i], f"{mean_abs[i]:.6f}"] for i in top5_idx],
        ),
        "",
        "SHAP additivity passed for the highest-risk, median-risk, and lowest-risk test orders "
        "(base value + sum(SHAP) vs raw log-odds margin).",
    ]
    report_path.write_text(existing + "\n".join(detail), encoding="utf-8")
    print("Detailed cancellation audit complete:", best_name, "threshold", threshold)


if __name__ == "__main__":
    main()
