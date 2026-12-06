"""Run customer segmentation, basket anomaly detection, and restaurant recommendations."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.partc import (
    CUSTOMER_FEATURES,
    precision_at_k,
    rank_restaurants,
    recall_at_k,
)


SEED = 42
warnings.filterwarnings("ignore", category=RuntimeWarning)


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join([
        "| " + " | ".join(fmt(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *[
            "| " + " | ".join(fmt(value) for value in row) + " |"
            for row in rows
        ],
    ])


def name_segment(profile: pd.Series) -> str:
    """Create a descriptive name from the standardized behavioural profile."""
    if profile["late_night_share"] >= 0.25:
        name = "Late-night-premium"
    elif profile["promo_share"] >= 0.30:
        name = "Promotion-sensitive"
    elif profile["avg_order_value_inr"] >= 550:
        name = "Premium-basket"
    else:
        name = "Price-conscious"

    if profile["monthly_orders"] >= 8:
        name = "Frequent-" + name.lower()
    return name


def run_segmentation_stage(customers: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, Pipeline]:
    features = customers[CUSTOMER_FEATURES].copy()

    # Keep city out of the behavioural clustering features. It is useful for
    # profiling but would duplicate location rather than behavioural intent.
    silhouettes: dict[int, float] = {}
    inertia: dict[int, float] = {}
    for k in range(2, 7):
        candidate = Pipeline([
            ("scaler", StandardScaler()),
            ("cluster", KMeans(n_clusters=k, n_init=20, random_state=SEED)),
        ])
        labels = candidate.fit_predict(features)
        scaled = candidate.named_steps["scaler"].transform(features)
        silhouettes[k] = float(silhouette_score(scaled, labels))
        inertia[k] = float(candidate.named_steps["cluster"].inertia_)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("cluster", KMeans(n_clusters=3, n_init=20, random_state=SEED)),
    ])
    labels = model.fit_predict(features)
    customers = customers.copy()
    customers["segment"] = labels

    profile = (
        customers.groupby("segment")[CUSTOMER_FEATURES]
        .mean()
        .reset_index()
    )
    profile["customer_count"] = customers.groupby("segment").size().to_numpy()

    cluster_names = {}
    for row in profile.to_dict("records"):
        cluster_names[int(row["segment"])] = name_segment(pd.Series(row))
    customers["segment_name"] = customers["segment"].map(cluster_names)

    profile["segment_name"] = profile["segment"].map(cluster_names)
    profile = profile.sort_values("segment")

    joblib.dump(model, "models/customer_segmenter.joblib")
    joblib.dump(
        {
            "features": CUSTOMER_FEATURES,
            "cluster_names": cluster_names,
        },
        "models/customer_segment_metadata.joblib",
    )

    metrics = {
        "customer_count": float(len(customers)),
        "cluster_count": 3.0,
        "silhouette_score": float(silhouette_score(
            model.named_steps["scaler"].transform(features), labels
        )),
        "inertia": float(model.named_steps["cluster"].inertia_),
        **{f"k{key}_silhouette": value for key, value in silhouettes.items()},
    }
    customers.to_csv("data/customer_segments.csv", index=False)
    return metrics, profile, model


def run_anomaly_stage(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    contamination = min(0.05, 120 / len(train))

    detector = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        max_samples="auto",
        random_state=SEED,
        n_jobs=-1,
    )
    detector.fit(train[features])

    truth_ids = set(
        pd.read_csv("data/anomaly_truth.csv", dtype={"order_id": int})["order_id"]
    )
    truth = test["order_id"].astype(int).isin(truth_ids).astype(int).to_numpy()
    scores = -detector.score_samples(test[features])
    predicted = (detector.predict(test[features]) == -1).astype(int)

    k = min(120, len(test))
    top_k = np.argsort(-scores)[:k]
    metrics = {
        "roc_auc": float(roc_auc_score(truth, scores)) if truth.sum() else 0.0,
        "average_precision": float(average_precision_score(truth, scores)) if truth.sum() else 0.0,
        "precision_at_120": float(truth[top_k].sum() / k),
        "flagged_rows": int(predicted.sum()),
        "contamination": float(contamination),
    }
    joblib.dump(detector, "models/anomaly_detector.joblib")
    return metrics


def run_recommendation_stage() -> tuple[dict[str, float], list[tuple[int, list[int]]]]:
    interactions = pd.read_csv("data/interactions.csv")
    train, test = train_test_split(
        interactions,
        test_size=0.20,
        random_state=SEED,
    )

    pivot = train.pivot_table(
        index="user_id",
        columns="restaurant_id",
        values="rating",
        aggfunc="mean",
    )
    user_means = pivot.mean(axis=1)
    global_mean = float(train["rating"].mean())
    centered = pivot.sub(user_means, axis=0).fillna(0.0)

    score_lookup: dict[int, dict[int, float]] = {}
    if len(pivot.index) > 1:
        components = min(30, len(pivot.index) - 1, len(pivot.columns))
        svd = TruncatedSVD(
            n_components=max(1, components),
            random_state=SEED,
        )
        reconstructed = svd.fit_transform(centered) @ svd.components_
        for row, user_id in enumerate(pivot.index.astype(int)):
            score_lookup[int(user_id)] = {
                int(restaurant_id): float(user_means.loc[user_id] + reconstructed[row, column])
                for column, restaurant_id in enumerate(pivot.columns.astype(int))
            }

    restaurant_means = (
        train.groupby("restaurant_id")["rating"].mean().to_dict()
    )
    restaurant_ids = sorted(set(range(1, 81)))
    errors: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    examples: list[tuple[int, list[int]]] = []

    for user_id, group in test.groupby("user_id"):
        user_id = int(user_id)
        seen = set(
            interactions.loc[
                interactions["user_id"] == user_id,
                "restaurant_id",
            ].astype(int)
        )
        relevant = set(
            group.loc[group["rating"] >= 4, "restaurant_id"].astype(int)
        )
        ranked = rank_restaurants(
            user_id,
            seen,
            score_lookup,
            {int(k): float(v) for k, v in restaurant_means.items()},
            restaurant_ids,
            global_mean,
        )
        if len(examples) < 5:
            examples.append((user_id, ranked))

        precisions.append(precision_at_k(ranked, relevant))
        recalls.append(recall_at_k(ranked, relevant))
        for row in group.itertuples(index=False):
            predicted = score_lookup.get(user_id, {}).get(
                int(row.restaurant_id),
                restaurant_means.get(int(row.restaurant_id), global_mean),
            )
            errors.append(float(row.rating - predicted) ** 2)

    metrics = {
        "rmse": float(np.sqrt(np.mean(errors))) if errors else 0.0,
        "precision_at_5": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_5": float(np.mean(recalls)) if recalls else 0.0,
    }
    joblib.dump(
        {
            "scores": score_lookup,
            "restaurant_means": restaurant_means,
            "global_mean": global_mean,
            "restaurant_ids": restaurant_ids,
        },
        "models/recommender.joblib",
    )
    return metrics, examples


def main() -> None:
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    customers = pd.read_csv("data/customers.csv")
    segmentation_metrics, segmentation_profile, _ = run_segmentation_stage(customers)

    train = pd.read_csv("data/train_imputed.csv")
    test = pd.read_csv("data/test_imputed.csv")
    anomaly_metrics = run_anomaly_stage(train, test)
    recommendation_metrics, recommendation_examples = run_recommendation_stage()

    report = [
        "# Part C — Customer Segmentation, Anomaly Detection, and Recommendations",
        "",
        "## Reproducibility",
        "",
        f"Run `python scripts/partC_customer_intelligence.py` from the repository root.",
        f"Random seed: **{SEED}**.",
        "",
        "## 1. Customer segmentation",
        "",
        "A three-cluster K-means model is fit on standardized monthly orders, average order value,",
        "promo share, and late-night share. `city` is retained for profiling but excluded from clustering.",
        "",
        markdown_table(
            ["Metric", "Value"],
            [[name, value] for name, value in segmentation_metrics.items()],
        ),
        "",
        "### Segment profiles",
        "",
        markdown_table(
            ["Segment", "Name", "Customers", "Monthly orders",
             "Avg order value", "Promo share", "Late-night share"],
            [
                [
                    int(row["segment"]),
                    row["segment_name"],
                    int(row["customer_count"]),
                    row["monthly_orders"],
                    row["avg_order_value_inr"],
                    row["promo_share"],
                    row["late_night_share"],
                ]
                for row in segmentation_profile.to_dict("records")
            ],
        ),
        "",
        "The segment assignment and behaviour profile are written to `data/customer_segments.csv`.",
        "",
        "## 2. Basket anomaly detection",
        "",
        "Isolation Forest uses basket size, basket value, distance, preparation time, and rider load.",
        "Its contamination level is capped at 5 percent.",
        "",
        markdown_table(
            ["Metric", "Value"],
            [[name, value] for name, value in anomaly_metrics.items()],
        ),
        "",
        "## 3. Restaurant recommendations",
        "",
        "A mean-centred Truncated SVD collaborative filter is trained on an 80/20 interaction split.",
        "Recommendations exclude all restaurants already rated by the target user.",
        "",
        markdown_table(
            ["Metric", "Value"],
            [[name, value] for name, value in recommendation_metrics.items()],
        ),
        "",
        "### Example recommendations",
        "",
        markdown_table(
            ["User", "Top 5 restaurant IDs"],
            [[user_id, ", ".join(map(str, items))]
             for user_id, items in recommendation_examples],
        ),
    ]
    Path("reports/partC_customer_intelligence.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("Part C pipeline complete")
    print("Segmentation:", segmentation_metrics)
    print("Anomalies:", anomaly_metrics)
    print("Recommendations:", recommendation_metrics)


if __name__ == "__main__":
    main()
