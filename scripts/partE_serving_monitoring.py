"""Package the trained models for serving and generate monitoring evidence."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.parte import (
    ANOMALY_FEATURES,
    DELIVERY_CATEGORICAL,
    DELIVERY_NUMERIC,
    ModelRegistry,
    cancellation_fairness_report,
    monitor_drift,
)
from mlops.pipeline_gates import evaluate_release_gates


SEED = 42


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join([
        "| " + " | ".join(fmt(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(fmt(value) for value in row) + " |" for row in rows],
    ])


def main() -> None:
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    registry = ModelRegistry(ROOT)
    health = registry.health()
    release_gates = evaluate_release_gates(ROOT)
    missing = [
        name for name, details in health["artifacts"].items()
        if not details["available"]
    ]
    if missing:
        raise SystemExit(
            "Missing model artifacts: "
            + ", ".join(missing)
            + ". Run Parts B, C, and D first."
        )

    train = pd.read_csv("data/train_imputed.csv")
    test = pd.read_csv("data/test_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    train_joined = train.merge(restaurants, on="restaurant_id", how="left")
    train_joined = train_joined.merge(
        customers.drop(columns=["city"], errors="ignore"),
        on="customer_id",
        how="left",
    ).rename(columns={
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
        "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share",
        "late_night_share": "customer_late_night_share",
    })
    test_joined = test.merge(restaurants, on="restaurant_id", how="left")
    test_joined = test_joined.merge(
        customers.drop(columns=["city"], errors="ignore"),
        on="customer_id",
        how="left",
    ).rename(columns={
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
        "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share",
        "late_night_share": "customer_late_night_share",
    })

    drift_features = (
        DELIVERY_NUMERIC + DELIVERY_CATEGORICAL
    )
    drift = monitor_drift(
        train_joined,
        test_joined,
        drift_features,
        psi_threshold=0.25,
    )

    cancellation_probabilities = registry.cancellation.predict_proba(
        test_joined[DELIVERY_NUMERIC + DELIVERY_CATEGORICAL]
    )[:, 1]
    fairness = cancellation_fairness_report(
        test_joined,
        np.asarray(cancellation_probabilities),
    )

    manifest_artifacts = {}
    for name, details in health["artifacts"].items():
        manifest_artifacts[name] = {
            "filename": details["filename"] if "filename" in details else (
                {
                    "delivery": "delivery_model.joblib",
                    "cancellation": "cancellation_model.joblib",
                    "anomaly": "anomaly_detector.joblib",
                    "recommender": "recommender.joblib",
                    "support_classifier": "support_ticket_classifier.joblib",
                    "support_retriever": "support_retriever.joblib",
                }[name]
            ),
            "sha256": details["sha256"],
            "status": "ready" if details["available"] else "missing",
        }

    manifest = {
        "registry_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_seed": SEED,
        "artifacts": manifest_artifacts,
        "monitoring": {
            "drift": drift,
            "fairness": fairness,
        },
        "responsible_ai": {
            "pii_redaction": True,
            "prompt_injection_guardrail": True,
            "support_grounding_required": True,
            "human_escalation_enabled": True,
            "notes": [
                "Cancellation predictions are decision support and must not automatically deny an order.",
                "Support answers are synthesized only from approved local policy documents.",
                "City is used only for slicing fairness and is not a customer-segmentation feature.",
            ],
        },
        "release_gates": release_gates,
    }
    Path("models/model_registry.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    drift_rows = [
        [row["feature"], row["psi"], "ALERT" if row["drifted"] else "OK"]
        for row in drift["features"]
    ]
    fairness_rows = [
        [
            row["city"], row["count"], row["roc_auc"],
            row["false_positive_rate"], row["false_negative_rate"],
        ]
        for row in fairness.get("slices", [])
    ]

    sample = test_joined.iloc[[0]]
    delivery_example = registry.predict_delivery(sample)
    cancellation_example = registry.predict_cancellation(sample)
    anomaly_example = registry.predict_anomaly(sample)
    support_example = registry.answer_support(
        "My cancelled order has not received a refund."
    )

    report = [
        "# Part E — Serving, MLOps, Monitoring, and Responsible AI",
        "",
        "## Reproducibility",
        "",
        "Run `python scripts/partE_serving_monitoring.py` after Parts B, C, and D.",
        "Start the API with `python -m uvicorn app:app --host 0.0.0.0 --port 8000`.",
        "Model seed: **42**.",
        "",
        "## 1. Model registry and serving",
        "",
        "The registry validates all required joblib artifacts, records immutable SHA-256 hashes",
        "in `models/model_registry.json`, and exposes one consistent interface for prediction.",
        "",
        markdown_table(
            ["Artifact", "Status", "SHA-256"],
            [
                [name, "READY" if details["available"] else "MISSING",
                 (details["sha256"] or "")[:16] + ("..." if details["sha256"] else "")]
                for name, details in health["artifacts"].items()
            ],
        ),
        "",
        "### API endpoints",
        "",
        "| Method | Endpoint | Purpose |",
        "| --- | --- | --- |",
        "| GET | `/health` | Artifact availability and hashes |",
        "| POST | `/predict/delivery` | Delivery ETA prediction |",
        "| POST | `/predict/cancellation` | Cancellation probability and risk tier |",
        "| POST | `/predict/anomaly` | Basket anomaly flag and score |",
        "| POST | `/recommend` | Restaurant ranking for a user |",
        "| POST | `/support` | Guardrailed grounded support response |",
        "",
        "## 2. Monitoring",
        "",
        "Population Stability Index (PSI) compares training and test distributions.",
        "A PSI of 0.25 or above is treated as an alert and should trigger an investigation",
        "before retraining or rollout.",
        "",
        markdown_table(
            ["Feature", "PSI", "Status"],
            drift_rows,
        ),
        "",
        markdown_table(
            ["Monitor", "Value"],
            [
                ["Overall drift alert", "YES" if drift["alert"] else "NO"],
                ["Drift threshold", drift["threshold"]],
            ],
        ),
        "",
        "## Release gates",
        "",
        markdown_table(
            ["Gate", "Status"],
            [[name, "PASS" if value else "FAIL"] for name, value in release_gates.items()],
        ),
        "",
        "## 3. Responsible AI and fairness",
        "",
        "Cancellation metrics are sliced by city for auditing. These slices are monitoring",
        "signals, not identities or protected-feature model inputs.",
        "",
        markdown_table(
            ["City", "Count", "ROC-AUC", "False-positive rate", "False-negative rate"],
            fairness_rows,
        ),
        "",
        markdown_table(
            ["Metric", "Value"],
            [
                ["FPR spread", fairness.get("false_positive_rate_spread", 0.0)],
                ["Support PII redaction", "Enabled"],
                ["Support prompt-injection guardrail", "Enabled"],
                ["Support policy grounding", "Required"],
                ["Human escalation", "Enabled for high priority or low confidence"],
            ],
        ),
        "",
        "The platform keeps support answers grounded in local documents, redacts identifiers",
        "before logging or classification, avoids unsupported policy claims, and escalates",
        "uncertain or urgent requests. Cancellation risk is advisory rather than an automatic",
        "order denial.",
        "",
        "## 4. Smoke-test examples",
        "",
        markdown_table(
            ["Capability", "Example result"],
            [
                ["Delivery", delivery_example],
                ["Cancellation", cancellation_example],
                ["Anomaly", anomaly_example],
                ["Support status", support_example.get("status")],
            ],
        ),
    ]
    Path("reports/partE_serving_monitoring.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )
    print("Part E serving and monitoring complete")
    print("Drift alert:", drift["alert"])
    print("Registry:", "models/model_registry.json")
    print("Report:", "reports/partE_serving_monitoring.md")


if __name__ == "__main__":
    main()
