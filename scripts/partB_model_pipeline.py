"""Run every Part B modelling and support-intelligence stage."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.partb import join_order_dimensions, precision_at_k, recall_at_k


SEED = 42
warnings.filterwarnings("ignore", category=RuntimeWarning)


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(fmt(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(fmt(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def run_delivery_stage(train: pd.DataFrame, test: pd.DataFrame) -> tuple[list[list[object]], Pipeline]:
    numeric = [
        "items", "order_value_inr", "distance_km", "prep_time_min",
        "rider_load", "promo_used", "restaurant_rating", "restaurant_avg_prep_min",
        "restaurant_price_tier", "customer_monthly_orders",
        "customer_avg_order_value_inr", "customer_promo_share", "customer_late_night_share",
    ]
    categorical = ["city", "weather", "payment_mode", "cuisine"]

    baseline_pred = np.repeat(train["delivery_time_min"].mean(), len(test))
    baseline_rows = [
        ["Mean baseline", mean_absolute_error(test["delivery_time_min"], baseline_pred),
         np.sqrt(mean_squared_error(test["delivery_time_min"], baseline_pred)),
         r2_score(test["delivery_time_min"], baseline_pred)],
    ]

    preprocessor = make_preprocessor(numeric, categorical)
    models = [
        ("Linear regression", LinearRegression()),
        ("Random forest", RandomForestRegressor(
            n_estimators=100, max_depth=14, min_samples_leaf=2,
            random_state=SEED, n_jobs=-1,
        )),
    ]
    best_name = ""
    best_pipeline = None
    best_mae = float("inf")
    rows = baseline_rows.copy()
    for name, estimator in models:
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(train[numeric + categorical], train["delivery_time_min"])
        prediction = pipeline.predict(test[numeric + categorical])
        mae = mean_absolute_error(test["delivery_time_min"], prediction)
        rmse = np.sqrt(mean_squared_error(test["delivery_time_min"], prediction))
        r2 = r2_score(test["delivery_time_min"], prediction)
        rows.append([name, mae, rmse, r2])
        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None
    joblib.dump(best_pipeline, "models/delivery_model.joblib")
    return rows + [["Selected model", best_name, best_mae]], best_pipeline


def run_cancellation_stage(train: pd.DataFrame, test: pd.DataFrame) -> tuple[list[list[object]], Pipeline]:
    numeric = [
        "items", "order_value_inr", "distance_km", "prep_time_min",
        "rider_load", "promo_used", "restaurant_rating", "restaurant_avg_prep_min",
        "restaurant_price_tier", "customer_monthly_orders",
        "customer_avg_order_value_inr", "customer_promo_share", "customer_late_night_share",
    ]
    categorical = ["city", "weather", "payment_mode", "cuisine"]

    preprocessor = make_preprocessor(numeric, categorical)
    models = [
        ("Logistic regression", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED,
        )),
        ("Random forest", RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=3,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )),
    ]
    rows: list[list[object]] = []
    best = None
    best_roc = -1.0
    for name, estimator in models:
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(train[numeric + categorical], train["cancelled"])
        probability = pipeline.predict_proba(test[numeric + categorical])[:, 1]
        prediction = (probability >= 0.5).astype(int)
        roc = roc_auc_score(test["cancelled"], probability)
        ap = average_precision_score(test["cancelled"], probability)
        precision = precision_score(test["cancelled"], prediction, zero_division=0)
        recall = recall_score(test["cancelled"], prediction, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(test["cancelled"], prediction).ravel()
        rows.append([name, roc, ap, precision, recall, tn, fp, fn, tp])
        if roc > best_roc:
            best_roc = roc
            best = pipeline

    assert best is not None
    joblib.dump(best, "models/cancellation_model.joblib")
    return rows, best


def run_recommendation_stage() -> tuple[dict[str, float], list[tuple[int, list[int]]]]:
    interactions = pd.read_csv("data/interactions.csv")
    train, test = train_test_split(interactions, test_size=0.20, random_state=SEED)

    pivot = train.pivot_table(index="user_id", columns="restaurant_id", values="rating", aggfunc="mean")
    global_mean = float(train["rating"].mean())
    pivot_filled = pivot.fillna(pivot.mean(axis=1).to_frame("mean").iloc[:, 0])
    pivot_filled = pivot_filled.apply(lambda column: column.fillna(global_mean))

    if len(pivot) > 1:
        components = min(30, len(pivot) - 1, len(pivot.columns))
        svd = TruncatedSVD(n_components=max(2, components), random_state=SEED)
        matrix = svd.fit_transform(pivot_filled)
        reconstructed = matrix @ svd.components_
        rec_user_ids = pivot.index.to_numpy()
        rec_restaurants = pivot.columns.to_numpy()
        score_lookup = {
            int(user): dict(zip(rec_restaurants, reconstructed[row]))
            for row, user in enumerate(rec_user_ids)
        }
    else:
        score_lookup = {}

    restaurant_means = train.groupby("restaurant_id")["rating"].mean().sort_values(ascending=False)
    popular = restaurant_means.index.astype(int).tolist()
    errors = []
    precisions = []
    recalls = []
    examples: list[tuple[int, list[int]]] = []

    for user_id, group in test.groupby("user_id"):
        seen = set(interactions.loc[interactions["user_id"] == user_id, "restaurant_id"])
        relevant = set(group.loc[group["rating"] >= 4, "restaurant_id"].astype(int))
        ranked = sorted(
            set(range(1, 81)) - seen,
            key=lambda restaurant: score_lookup.get(int(user_id), {}).get(restaurant, restaurant_means.get(restaurant, global_mean)),
            reverse=True,
        )
        ranked = ranked[:5]
        if ranked:
            examples.append((int(user_id), [int(item) for item in ranked]))
        for _, row in group.iterrows():
            predicted = score_lookup.get(int(user_id), {}).get(
                int(row["restaurant_id"]),
                restaurant_means.get(int(row["restaurant_id"]), global_mean),
            )
            errors.append(float(row["rating"] - predicted) ** 2)
        precisions.append(precision_at_k(ranked, relevant))
        recalls.append(recall_at_k(ranked, relevant))

    metrics = {
        "rmse": float(np.sqrt(np.mean(errors))),
        "precision_at_5": float(np.mean(precisions)),
        "recall_at_5": float(np.mean(recalls)),
    }
    joblib.dump(
        {"scores": score_lookup, "restaurant_means": restaurant_means.to_dict(), "global_mean": global_mean},
        "models/recommender.joblib",
    )
    return metrics, examples[:5]


def run_anomaly_stage(clean_train: pd.DataFrame, clean_test: pd.DataFrame) -> dict[str, float]:
    features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    contamination = min(0.05, 120 / len(clean_train))
    detector = IsolationForest(
        n_estimators=200, contamination=contamination,
        random_state=SEED, n_jobs=-1,
    )
    detector.fit(clean_train[features])
    test_truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"].astype(int))
    truth = clean_test["order_id"].astype(int).isin(test_truth).astype(int).to_numpy()
    scores = -detector.score_samples(clean_test[features])
    predicted = (detector.predict(clean_test[features]) == -1).astype(int)

    k = min(120, len(clean_test))
    top_k = np.argsort(-scores)[:k]
    top_k_precision = float(truth[top_k].sum() / k)
    metrics = {
        "roc_auc": float(roc_auc_score(truth, scores)) if truth.sum() else 0.0,
        "average_precision": float(average_precision_score(truth, scores)) if truth.sum() else 0.0,
        "precision_at_120": top_k_precision,
        "flagged_rows": int(predicted.sum()),
    }
    joblib.dump(detector, "models/anomaly_detector.joblib")
    return metrics


def run_support_stage() -> tuple[list[list[object]], dict[str, float]]:
    tickets = pd.read_csv("data/tickets.csv")
    train, test = train_test_split(
        tickets, test_size=0.20, random_state=SEED,
        stratify=tickets["category"],
    )
    nb_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    nb_matrix = nb_vectorizer.fit_transform(train["text"])
    nb_test_matrix = nb_vectorizer.transform(test["text"])

    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score

    nb = MultinomialNB()
    nb.fit(nb_matrix, train["category"])
    nb_accuracy = accuracy_score(test["category"], nb.predict(nb_test_matrix))

    svm_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    svm_matrix = svm_vectorizer.fit_transform(train["text"])
    svm_test_matrix = svm_vectorizer.transform(test["text"])
    svm = LinearSVC(random_state=SEED)
    svm.fit(svm_matrix, train["category"])
    svm_accuracy = accuracy_score(test["category"], svm.predict(svm_test_matrix))

    ticket_counts = train["category"].value_counts()
    baseline_accuracy = float(
        test["category"].eq(ticket_counts.index[0]).mean()
    )

    docs = json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    retrieval = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
    )
    document_matrix = retrieval.fit_transform([doc["text"] for doc in docs])
    query_matrix = retrieval.transform([item["question"] for item in golden])
    similarities = (query_matrix @ document_matrix.T).toarray()
    top_indices = similarities.argmax(axis=1)
    retrieved = [docs[int(index)]["doc_id"] for index in top_indices]
    expected = [item["expected_doc_id"] for item in golden]
    retrieval_accuracy = float(np.mean(np.array(retrieved) == np.array(expected)))

    joblib.dump(
        {"vectorizer": svm_vectorizer, "classifier": svm},
        "models/support_ticket_classifier.joblib",
    )
    joblib.dump(
        {"vectorizer": retrieval, "documents": docs},
        "models/support_retriever.joblib",
    )

    classification_rows = [
        ["Majority baseline", baseline_accuracy],
        ["Multinomial Naive Bayes", nb_accuracy],
        ["Linear SVM", svm_accuracy],
    ]
    retrieval_metrics = {
        "retrieval_top1_accuracy": retrieval_accuracy,
        "retrieved_correct": int(sum(a == b for a, b in zip(retrieved, expected))),
        "retrieval_total": len(golden),
    }
    return classification_rows, retrieval_metrics


def main() -> None:
    Path("models").mkdir(exist_ok=True)
    train = pd.read_csv("data/train_imputed.csv")
    test = pd.read_csv("data/test_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    train = join_order_dimensions(train, restaurants, customers)
    test = join_order_dimensions(test, restaurants, customers)

    train = train.rename(columns={
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
        "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share",
        "late_night_share": "customer_late_night_share",
    })
    test = test.rename(columns={
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
        "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share",
        "late_night_share": "customer_late_night_share",
    })

    delivery_rows, _ = run_delivery_stage(train, test)
    cancellation_rows, _ = run_cancellation_stage(train, test)
    recommendation_metrics, recommendation_examples = run_recommendation_stage()
    cleaned_raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    # The imputed test is already cleaned and split; anomaly truth is evaluated against test IDs.
    anomaly_metrics = run_anomaly_stage(
        train.drop(columns=["restaurant_rating", "restaurant_avg_prep_min",
                            "restaurant_price_tier", "customer_monthly_orders",
                            "customer_avg_order_value_inr", "customer_promo_share",
                            "customer_late_night_share", "cuisine", "city",
                            "weather", "payment_mode"], errors="ignore"),
        test.drop(columns=["restaurant_rating", "restaurant_avg_prep_min",
                           "restaurant_price_tier", "customer_monthly_orders",
                           "customer_avg_order_value_inr", "customer_promo_share",
                           "customer_late_night_share", "cuisine", "city",
                           "weather", "payment_mode"], errors="ignore"),
    )
    ticket_rows, retrieval_metrics = run_support_stage()

    report = [
        "# Part B — Predictive, Recommender, and Support Models",
        "",
        "## Reproducibility",
        "",
        f"Run `python scripts/partB_model_pipeline.py` from the repository root. "
        f"Model seed: **{SEED}**. The Part A train/test split and imputation are reused.",
        "",
        "## 1. Delivery-time prediction",
        "",
        "`refund_issued`, `cancelled`, identifiers, and timestamps are excluded as targets or leakage.",
        "",
        markdown_table(
            ["Model", "MAE (minutes)", "RMSE (minutes)", "R2"],
            delivery_rows,
        ),
        "",
        "## 2. Cancellation-risk classification",
        "",
        "`refund_issued` and `delivery_time_min` are excluded from cancellation features.",
        "",
        markdown_table(
            ["Model", "ROC-AUC", "PR-AUC", "Precision", "Recall", "TN", "FP", "FN", "TP"],
            cancellation_rows,
        ),
        "",
        "## 3. Restaurant recommendations",
        "",
        "A mean-centered Truncated SVD collaborative filter is trained on the 80/20 interaction split.",
        "",
        markdown_table(
            ["Metric", "Value"],
            [[name, value] for name, value in recommendation_metrics.items()],
        ),
        "",
        "Example recommendations:",
        "",
        markdown_table(
            ["User", "Top 5 restaurant IDs"],
            [[user_id, ", ".join(map(str, items))] for user_id, items in recommendation_examples],
        ),
        "",
        "## 4. Basket anomaly detection",
        "",
        "Isolation Forest uses basket size, value, distance, preparation time, and rider load.",
        "",
        markdown_table(
            ["Metric", "Value"],
            [[name, value] for name, value in anomaly_metrics.items()],
        ),
        "",
        "## 5. Support ticket classification",
        "",
        markdown_table(
            ["Model", "Test accuracy"],
            ticket_rows,
        ),
        "",
        "## 6. Policy retrieval assistant",
        "",
        markdown_table(
            ["Metric", "Value"],
            [[name, value] for name, value in retrieval_metrics.items()],
        ),
        "",
        "The retriever is grounded only in `data/help_center.json`; it returns the top policy document "
        "and should not invent a policy.",
    ]
    Path("reports").mkdir(exist_ok=True)
    Path("reports/partB_model_report.md").write_text("\n".join(report), encoding="utf-8")

    print("Part B pipeline complete")
    print("Delivery:", delivery_rows)
    print("Cancellation:", cancellation_rows)
    print("Recommendations:", recommendation_metrics)
    print("Anomalies:", anomaly_metrics)
    print("Ticket classification:", ticket_rows)
    print("Retrieval:", retrieval_metrics)


if __name__ == "__main__":
    main()
