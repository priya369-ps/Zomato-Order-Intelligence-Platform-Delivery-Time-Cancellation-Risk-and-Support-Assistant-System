# ETA model card

The ETA pipeline predicts delivery time from order, restaurant, customer, and route context. It uses the common Part A split and is intended for operational ETA estimates, not customer guarantees.

## Intended use
Provide an estimated delivery duration for order operations and customer display.

## Training data
The common 80/20 Part A split, with training-fitted preprocessing and the same test
orders reserved for final reporting.

## Metrics and segments
Metrics and segment error analysis are reported by the Stage 1 script/report.
The test set must not be used for model or hyperparameter selection.

## Limitations and ethical considerations
ETA estimates can vary by rider availability, restaurant behavior, traffic and
weather. Estimates should show uncertainty and should not be represented as a
guarantee. City is operational context, not an entitlement signal.
