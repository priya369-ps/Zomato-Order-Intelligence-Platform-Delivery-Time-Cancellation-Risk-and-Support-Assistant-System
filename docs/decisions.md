# Design decisions

## Decision records

| Decision | Context | Consequence |
|---|---|---|
| One common seeded split | Part B stages must remain comparable | Test-set isolation and reproducibility improve; retraining requires rerunning the split |
| Training-only statistics | Cleaning, imputation and feature statistics can leak test information | Slightly more implementation effort; final test metrics are more defensible |
| Deterministic grounded support fallback | External/local language models or downloads may be unavailable | Offline reproducibility and guardrails improve; answer synthesis is less fluent |
| Advisory cancellation actions | Cancellation predictions can affect customer-facing operations | Human oversight is retained; maximum automation remains limited |

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Model drift | Medium | Incorrect ETA/risk predictions | PSI monitoring and retraining gates |
| Rare-class misclassification | High | Wasted dispatch or unnecessary outreach | Cost threshold, PR-AUC and human bands |
| Unsupported support answers | Low/Medium | Customer harm or policy misinformation | Local corpus grounding and guardrails |
| PII leakage | Medium | Privacy harm | Redaction and restricted logging |
| Dependency/model download failure | Medium | Reproduction failure | Pinned dependencies and deterministic fallbacks |
