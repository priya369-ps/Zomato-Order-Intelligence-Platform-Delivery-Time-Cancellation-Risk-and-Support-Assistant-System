# Zomato Order Intelligence Platform

This repository contains the synthetic order data and the Part A cleaning and
statistical audit for the fictional capstone. The dataset generator is
deterministic (seed 2026); it uses no real Zomato data or policies.

## Part A reproduction

Install the pinned dependencies and run these commands from the repository
root:

```text
python -m pip install -r requirements.txt
python data/generate_data.py
python scripts/partA_clean_and_audit.py
```

The audit script writes the reproducible train/test splits and their
train-imputed counterparts to `data/`, and writes the computed analysis to
`reports/partA_data_audit.md`. The split is stratified by cancellation using
seed 42. All learned imputation values and outlier fences are fit on training
data only.

## Data dictionary

| File | Columns and meaning |
|---|---|
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to customers; `restaurant_id` joins to restaurants; `order_ts` order time in year-first or day-first text format; `city` with inconsistent case, spaces, and “Bangalore” spelling; `items` item count; `order_value_inr` basket value in INR, sometimes text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or text `NA`); `payment_mode`; `promo_used` (0/1); `delivery_time_min` ETA target; `cancelled` cancellation target; `refund_issued` post-outcome field that must not be used as a model input. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; three latent behavioural segments. |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5); this is a separate rating panel, not the customer IDs in `customers.csv`. |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json` | 18 policy documents, each with `doc_id` and `text`. |
| `golden_set.json` | 16 retrieval questions, each with `question` and the expected `expected_doc_id`. |
| `anomaly_truth.csv` | `order_id` for the 120 injected abnormal baskets; reserved for anomaly-detector evaluation. |
| `train.csv`, `test.csv` | Cleaned order rows with training-derived `is_value_outlier` flags; original missing values are retained. |
| `train_imputed.csv`, `test_imputed.csv` | The same split with missing values filled using medians and weather mode fit on training rows only. |

## Part A files

- `src/cleaning.py` implements the four auditable cleaning steps, training-only
  IQR outlier flags, and train-fitted imputation.
- `scripts/partA_clean_and_audit.py` recreates the split, joins reference data,
  verifies NumPy calculations against pandas, runs the hypothesis tests, and
  writes the audit report.
- `reports/partA_data_audit.md` contains the results from the most recent run.

## Part B reproduction

After Part A has produced `data/train_imputed.csv` and `data/test_imputed.csv`,
run:

```text
python scripts/partB_model_pipeline.py
```

This trains delivery and cancellation models, builds a restaurant recommender,
evaluates basket anomalies, and trains the support assistant. Results are
written to `reports/partB_model_report.md` and reusable `.joblib` artifacts are
written to `models/`.

## Part C reproduction

After Part A has produced `data/train_imputed.csv` and `data/test_imputed.csv`,
run:

```text
python scripts/partC_customer_intelligence.py
```

This fits a three-cluster customer segmentation model, retrains basket anomaly
detection on the order test split, and builds a mean-centred restaurant
collaborative filter. Results are written to
`reports/partC_customer_intelligence.md`, customer assignments are written to
`data/customer_segments.csv`, and reusable models are written to `models/`.

## Part D reproduction

After Part A has produced the data and the support policy/golden-set JSON files,
run:

```text
python scripts/partD_support_assistant.py
```

This trains a ticket-category classifier, builds a grounded policy retriever,
applies PII/prompt-injection guardrails, and evaluates the golden set and
guardrail cases. Results are written to
`reports/partD_support_assistant.md`; reusable support artifacts are written to
`models/support_ticket_classifier.joblib` and
`models/support_retriever.joblib`.

## Part E reproduction

After Parts B, C, and D have produced the model artifacts, run:

```text
python scripts/partE_serving_monitoring.py
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Part E creates `models/model_registry.json`, writes the serving and monitoring
evidence to `reports/partE_serving_monitoring.md`, and exposes health,
prediction, recommendation, and grounded-support HTTP endpoints. Docker can
also start the API with `docker build -t zomato-intelligence .` followed by
`docker run --rm -p 8000:8000 zomato-intelligence`.

## Required stage entry points and neural challenger

```text
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
python scripts/partD_build_index.py
python tests/api_checks.py
```

The PyTorch cancellation challenger is written to `models/cancel_mlp.pt`;
the named ETA/cancellation aliases are `models/eta_pipeline.joblib` and
`models/cancel_pipeline.joblib`. The FastAPI package entry point is
`app/main.py` (`uvicorn app:app` or `uvicorn app.main:app`).

## Free-path and fallback choices

- The support retrieval implementation uses TF-IDF cosine similarity as the
  dense embedding fallback and a deterministic top-policy retriever. A
  cross-encoder is not downloaded; re-ranked results are reported identical
  to the candidate ranking when unavailable.
- The language-model/generative answer path uses the deterministic grounded
  stub allowed by the brief: it returns retrieved policy text rather than
  requiring an account-gated model.
- Docker was not assumed available; the Dockerfile is included and the API
  can be run locally with Uvicorn. The local stack is pinned in
  `requirements.txt`.
