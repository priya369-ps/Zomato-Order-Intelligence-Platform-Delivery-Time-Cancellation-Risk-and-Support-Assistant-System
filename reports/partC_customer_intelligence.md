# Part C — Customer Segmentation, Anomaly Detection, and Recommendations

## Reproducibility

Run `python scripts/partC_customer_intelligence.py` from the repository root.
Random seed: **42**.

## 1. Customer segmentation

A three-cluster K-means model is fit on standardized monthly orders, average order value,
promo share, and late-night share. `city` is retained for profiling but excluded from clustering.

| Metric | Value |
| --- | --- |
| customer_count | 1800 |
| cluster_count | 3 |
| silhouette_score | 0.705652 |
| inertia | 900.643 |
| k2_silhouette | 0.531868 |
| k3_silhouette | 0.705652 |
| k4_silhouette | 0.463725 |
| k5_silhouette | 0.29979 |
| k6_silhouette | 0.288446 |

### Segment profiles

| Segment | Name | Customers | Monthly orders | Avg order value | Promo share | Late-night share |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-night-premium | 338 | 5.07598 | 647.268 | 0.150118 | 0.401598 |
| 1 | Price-conscious | 842 | 3.06304 | 280.618 | 0.100843 | 0.0544537 |
| 2 | Frequent-promotion-sensitive | 620 | 9.00789 | 421.314 | 0.45079 | 0.0974194 |

The segment assignment and behaviour profile are written to `data/customer_segments.csv`.

## 2. Basket anomaly detection

Isolation Forest uses basket size, basket value, distance, preparation time, and rider load.
Its contamination level is capped at 5 percent.

| Metric | Value |
| --- | --- |
| roc_auc | 0.999919 |
| average_precision | 0.992283 |
| precision_at_120 | 0.216667 |
| flagged_rows | 37 |
| contamination | 0.0125418 |

## 3. Restaurant recommendations

A mean-centred Truncated SVD collaborative filter is trained on an 80/20 interaction split.
Recommendations exclude all restaurants already rated by the target user.

| Metric | Value |
| --- | --- |
| rmse | 1.2944 |
| precision_at_5 | 0 |
| recall_at_5 | 0 |

### Example recommendations

| User | Top 5 restaurant IDs |
| --- | --- |
| 1 | 42, 23, 53, 43, 31 |
| 4 | 60, 55, 72, 28, 58 |
| 6 | 31, 74, 12, 67, 6 |
| 7 | 12, 16, 53, 17, 39 |
| 9 | 42, 23, 53, 43, 31 |