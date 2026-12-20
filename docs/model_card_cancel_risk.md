# Cancellation-risk model card

The cancellation-risk pipeline estimates probability of cancellation on the common Part A test split. Threshold selection accounts for business costs and should be reviewed for operational changes.

## Intended use
Decision support for proactive confirmation or human review of potentially cancelled
orders. It must not automatically deny or cancel an order.

## Training data
The common 80/20 Part A split. Threshold selection uses stratified training
out-of-fold probabilities only.

## Metrics and segments
Report ROC-AUC, PR-AUC, precision, recall, confusion counts and cost per 1,000
orders overall and by city in the Stage 2 report. Fairness slices are audits, not
model inputs.

## Pseudonymisation and anonymisation
Pseudonymisation replaces direct identifiers with consistent tokens while a mapping
could potentially re-identify records. Anonymisation removes or transforms identifiers
so re-identification is not reasonably possible.

## Limitations and ethical considerations
The rare positive class and sampling/cost assumptions can change operational
performance. False positives create unnecessary outreach and false negatives can
create wasted dispatch. Human oversight is required for consequential actions.
