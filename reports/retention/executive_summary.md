# Customer retention: executive review

Independent public-sample study. No customer was contacted; no actual retention or savings are measured.

## Verified findings

- Primary holdout: 1,409 customers; calibrated Brier 0.137911 versus raw 0.167697. Lower is better.
- Primary ROC AUC 0.842641; validation-selected 5:1 threshold 0.14.
- Top 20% capacity: 282 customers contain 188 observed churners, capturing 50.3% of holdout churners at 66.7% precision and 2.51x lift.
- Default hypothetical scenario: 100 contacts, 500 cost units and 952.76 assumed net value units. This is a formula under assumed effectiveness, not an achieved return.

| Split seed | ROC AUC | Brier | Threshold |
|---|---:|---:|---:|
| 42 | 0.842641 | 0.137911 | 0.14 |
| 7 | 0.857038 | 0.130871 | 0.19 |
| 2026 | 0.840122 | 0.137393 | 0.16 |

## Decision

Use calibrated probabilities for a controlled retention-planning trial, with capacity and scenario assumptions visible. Do not infer intervention benefit from churn risk alone. Confirm costs and treatment response in a randomized experiment before operational allocation.

## Limitations

The IBM sample has no timestamped production horizon or retention treatment outcomes. Splits overlap, bootstrap intervals condition on one model, and the existing public holdout is not new external evidence. Score PSI compares static subsets rather than live periods. No causal, fairness, production or financial-performance guarantee is claimed.
