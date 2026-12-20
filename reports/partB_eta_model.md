# Stage 1 — ETA regression

## Problem framing
The target is `delivery_time_min`; this is a supervised regression problem. The success metric is RMSE in minutes. The baseline predicts the training-set mean for every order.

## Test result
- Baseline RMSE: 14.7496 minutes
- Ridge RMSE: 4.9224 minutes
- Relative improvement: 66.63%
- Success criterion met (at least 30% improvement): yes

## Feature and leakage register
`build_features` joins restaurants, extracts hour and peak-hour features, creates cyclical hour encoding, frequency encodes restaurants once from training counts, and adds rain/distance and distance-band features. Restaurant frequency counts are passed inside the saved pipeline and are computed on training data only. `refund_issued`, `cancelled`, identifiers and timestamps are not targets.

## Saved artifact
- SHA-256: `5006d75d856e2cde097bf77e9827b78e1ad57c305bfb5e7d08c038657531409d`
- Selection and final test reporting use the fixed Part A split; test rows are not used for choices.
