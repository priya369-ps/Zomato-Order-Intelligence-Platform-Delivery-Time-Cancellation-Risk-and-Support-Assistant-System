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
