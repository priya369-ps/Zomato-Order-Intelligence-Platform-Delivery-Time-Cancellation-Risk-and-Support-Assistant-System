# Part B — Predictive, Recommender, and Support Models

## Reproducibility

Run `python scripts/partB_model_pipeline.py` from the repository root. Model seed: **42**. The Part A train/test split and imputation are reused.

## 1. Delivery-time prediction

`refund_issued`, `cancelled`, identifiers, and timestamps are excluded as targets or leakage.

| Model | MAE (minutes) | RMSE (minutes) | R2 |
| --- | --- | --- | --- |
| Mean baseline | 11.3617 | 14.7496 | -7.76214e-05 |
| Linear regression | 4.12077 | 5.52127 | 0.859864 |
| Random forest | 4.41149 | 5.84393 | 0.843007 |
| Selected model | Linear regression | 4.12077 |

## 2. Cancellation-risk classification

`refund_issued` and `delivery_time_min` are excluded from cancellation features.

| Model | ROC-AUC | PR-AUC | Precision | Recall | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.812109 | 0.323592 | 0.162921 | 0.738854 | 1639 | 596 | 41 | 116 |
| Random forest | 0.777458 | 0.289052 | 0.281915 | 0.33758 | 2100 | 135 | 104 | 53 |

## 3. Restaurant recommendations

A mean-centered Truncated SVD collaborative filter is trained on the 80/20 interaction split.

| Metric | Value |
| --- | --- |
| rmse | 1.28468 |
| precision_at_5 | 0 |
| recall_at_5 | 0 |

Example recommendations:

| User | Top 5 restaurant IDs |
| --- | --- |
| 1 | 9, 8, 57, 10, 46 |
| 4 | 9, 10, 57, 8, 64 |
| 6 | 9, 57, 67, 8, 10 |
| 7 | 9, 8, 67, 57, 10 |
| 9 | 67, 57, 10, 7, 8 |

## 4. Basket anomaly detection

Isolation Forest uses basket size, value, distance, preparation time, and rider load.

| Metric | Value |
| --- | --- |
| roc_auc | 0.999837 |
| average_precision | 0.982619 |
| precision_at_120 | 0.216667 |
| flagged_rows | 35 |

## 5. Support ticket classification

| Model | Test accuracy |
| --- | --- |
| Majority baseline | 0.183333 |
| Multinomial Naive Bayes | 1 |
| Linear SVM | 1 |

## 6. Policy retrieval assistant

| Metric | Value |
| --- | --- |
| retrieval_top1_accuracy | 0.6875 |
| retrieved_correct | 11 |
| retrieval_total | 16 |

The retriever is grounded only in `data/help_center.json`; it returns the top policy document and should not invent a policy.