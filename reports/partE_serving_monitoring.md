# Part E — Serving, MLOps, Monitoring, and Responsible AI

## Reproducibility

Run `python scripts/partE_serving_monitoring.py` after Parts B, C, and D.
Start the API with `python -m uvicorn app:app --host 0.0.0.0 --port 8000`.
Model seed: **42**.

## 1. Model registry and serving

The registry validates all required joblib artifacts, records immutable SHA-256 hashes
in `models/model_registry.json`, and exposes one consistent interface for prediction.

| Artifact | Status | SHA-256 |
| --- | --- | --- |
| delivery | READY | a5bd386bbd79b878... |
| cancellation | READY | 396f4847cde38a29... |
| anomaly | READY | 32fbee5472561e43... |
| recommender | READY | 966f8b472ba0162a... |
| support_classifier | READY | 8854f2e4692da11b... |
| support_retriever | READY | 404d43db7ea28d86... |

### API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Artifact availability and hashes |
| POST | `/predict/delivery` | Delivery ETA prediction |
| POST | `/predict/cancellation` | Cancellation probability and risk tier |
| POST | `/predict/anomaly` | Basket anomaly flag and score |
| POST | `/recommend` | Restaurant ranking for a user |
| POST | `/support` | Guardrailed grounded support response |

## 2. Monitoring

Population Stability Index (PSI) compares training and test distributions.
A PSI of 0.25 or above is treated as an alert and should trigger an investigation
before retraining or rollout.

| Feature | PSI | Status |
| --- | --- | --- |
| items | 0.00475461 | OK |
| order_value_inr | 0.00214138 | OK |
| distance_km | 0.00328146 | OK |
| prep_time_min | 0.00429338 | OK |
| rider_load | 0.00155308 | OK |
| promo_used | 0.00030774 | OK |
| restaurant_rating | 0.00366357 | OK |
| restaurant_avg_prep_min | 0.00395224 | OK |
| restaurant_price_tier | 0.000222948 | OK |
| customer_monthly_orders | 0.00822343 | OK |
| customer_avg_order_value_inr | 0.00633122 | OK |
| customer_promo_share | 0.00887371 | OK |
| customer_late_night_share | 0.00726534 | OK |
| city | 0.00226396 | OK |
| weather | 0.000600858 | OK |
| payment_mode | 0.00116115 | OK |
| cuisine | 0.00521542 | OK |

| Monitor | Value |
| --- | --- |
| Overall drift alert | NO |
| Drift threshold | 0.25 |

## Release gates

| Gate | Status |
| --- | --- |
| artifact_availability | PASS |
| dockerfile_or_container_fallback | PASS |
| api_and_smoke_test_entry | PASS |
| model_files_under_25_mb | PASS |
| passed | PASS |

## 3. Responsible AI and fairness

Cancellation metrics are sliced by city for auditing. These slices are monitoring
signals, not identities or protected-feature model inputs.

| City | Count | ROC-AUC | False-positive rate | False-negative rate |
| --- | --- | --- | --- | --- |
| Bengaluru | 518 | 0.789128 | 0.28866 | 0.272727 |
| Delhi | 450 | 0.827012 | 0.223529 | 0.32 |
| Hyderabad | 426 | 0.870842 | 0.219144 | 0.172414 |
| Mumbai | 525 | 0.792964 | 0.324597 | 0.241379 |
| Pune | 473 | 0.801773 | 0.261574 | 0.292683 |

| Metric | Value |
| --- | --- |
| FPR spread | 0.105453 |
| Support PII redaction | Enabled |
| Support prompt-injection guardrail | Enabled |
| Support policy grounding | Required |
| Human escalation | Enabled for high priority or low confidence |

The platform keeps support answers grounded in local documents, redacts identifiers
before logging or classification, avoids unsupported policy claims, and escalates
uncertain or urgent requests. Cancellation risk is advisory rather than an automatic
order denial.

## 4. Smoke-test examples

| Capability | Example result |
| --- | --- |
| Delivery | [51.59001044409586] |
| Cancellation | [{'probability': 0.17407646263864618, 'risk': 'low'}] |
| Anomaly | [{'is_anomaly': 0, 'anomaly_score': 0.39210465268900047}] |
| Support status | answered |