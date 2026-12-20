# Stage 2 — Cancellation-risk classifier

## Framing
The positive class is `cancelled == 1`. Training positives=626; test positives=157. The never-cancelled dummy's test accuracy is 0.9344; no-skill PR-AUC reference is 0.0656.
Accuracy is misleading for a rare positive class, and ROC-AUC can hide poor precision-recall behavior under class imbalance.

## Business-cost threshold
- Selected out-of-fold threshold: 0.62
- Test cost at selected threshold: 5392.98 INR per 1,000 orders
- Test cost at 0.50: 5794.31 INR per 1,000 orders
- Test precision: 0.2174; recall: 0.5732
- Test TN/FP/FN/TP: (np.int64(1911), np.int64(324), np.int64(67), np.int64(90))

Threshold selection used 5-fold stratified out-of-fold training probabilities only; the test set was used only for final reporting. False negatives cost INR 120 and false positives INR 15.

## Human-oversight bands

| Probability band | Action | Orders per 1,000 test orders | Cost implication |
|---|---|---:|---|
| Below 0.62 | No action | 826.9 | Lowest-cost routine orders; residual false-negative risk remains |
| 0.62 to below 0.77 | Proactive confirmation message | 95.7 | False-positive confirmation cost; may reduce cancellations |
| 0.77 and above | Human support call | 77.3 | Highest outreach cost; targeted review for highest-risk orders |


## Detailed Stage 2 audit

Dummy accuracy and no-skill PR-AUC:
- Never-cancelled dummy test accuracy: 0.9344
- No-skill PR-AUC reference: 0.0656

Five approaches (stratified 5-fold CV, shuffle=True, random_state=42):
| Approach | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC fold SD |
|---|---|---|---|---|---|---|
| logistic default | 0.508957 | 0.057511 | 0.102494 | 0.260718 | 0.778855 | 0.035402 |
| logistic balanced | 0.152903 | 0.688533 | 0.250105 | 0.251901 | 0.777145 | 0.031456 |
| logistic SMOTE | 0.151806 | 0.685333 | 0.248470 | 0.254183 | 0.776950 | 0.030500 |
| random forest balanced | 0.315650 | 0.239644 | 0.272359 | 0.251497 | 0.769610 | 0.025276 |
| XGBoost | 0.176634 | 0.541537 | 0.266036 | 0.245379 | 0.753547 | 0.030928 |

Selected by mean CV PR-AUC: **logistic default**.

Out-of-fold threshold and test cost:
| Threshold | Selected threshold | Cost / 1000 | Precision | Recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| selected | 0.1 | 5518.394648829431 | 0.2073732718894009 | 0.5732484076433121 | 1891 | 344 | 67 | 90 |
| 0.50 | 0.5 | 7380.852842809364 | 0.55 | 0.07006369426751592 | 2226 | 9 | 146 | 11 |

Root Gini hand-computed=0.122291609574; library=0.122291609574; difference=1.110e-16.

Pruned and unpruned decision-tree PR-AUC:
| Tree | Train PR-AUC | Test PR-AUC |
|---|---|---|
| Unpruned | 1.0 | 0.09228666601970395 |
| Pruned | 0.2158932309996757 | 0.1989789334138338 |

XGBoost SHAP global top five:
| Feature | Mean absolute SHAP |
|---|---|
| numeric__distance_km | 0.466848 |
| numeric__rider_load | 0.460154 |
| numeric__order_value_inr | 0.439110 |
| categorical__payment_mode_cod | 0.410606 |
| numeric__promo_used | 0.245563 |

SHAP additivity passed for the highest-risk, median-risk, and lowest-risk test orders (base value + sum(SHAP) vs raw log-odds margin).