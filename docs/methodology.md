# Retention methodology and operations

## Business question

If a team can contact only a limited number of customers, which scores should it prioritize, how trustworthy are the probabilities, and how sensitive is the decision to assumptions? A churn model estimates risk. It does not identify who will respond to a retention offer.

## Reproduce

```bash
pip install -r requirements.txt
python -m src.download_data
python -m pytest -q
python -m src.retention_pipeline
python -m src.score_batch --input data/telco_customer_churn.csv --out /tmp/churn-batch --budget 500
```

The last command demonstrates scoring mechanics on the public sample, which includes training customers; do not treat its output as holdout performance. The reported holdout contact plan uses only primary holdout rows. Load only model files produced by this project or another trusted source: joblib deserialization can execute code.

The original command, python -m src.pipeline, still produces the historical-style reports. The new pipeline writes to reports/retention and models/retention.joblib, leaving the earlier reports intact. The manifest records the dataset checksum, versions, seeds and assumptions. A matching source hash is required to reproduce the published numbers.

## Architecture and modelling

Raw IBM CSV → validated customer rows → fixed stratified partitions → model selection → training-only calibration → validation decision rules → holdout scoring → budget plans, diagnostics and reports.

Numeric values use training medians and scaling. Categorical values use training modes and one-hot encoding with unknown categories ignored. Customer IDs and churn labels never enter predictors. Schema validation catches missing/extra features, duplicate IDs, malformed charges, infinite values and impossible negative costs or monetary inputs.

The selected family maximizes validation ROC AUC between the existing weighted logistic regression and random forest. For that family, the sigmoid-calibrated alternative uses five training folds. Each fold fits its own entire preprocessing/model pipeline on four folds and calibrates on the fifth. Ensemble probabilities average those fold estimators. The alternative with lower validation Brier score is used. This is a calibration-plus-refitting comparison, not calibration of an otherwise identical fixed predictor.

Brier score is mean squared probability error. ROC AUC describes ranking and is invariant to a strictly monotone transformation of a fixed score. Cross-validated ensemble calibration can change ranking slightly because the fitted models differ. Good ranking does not imply trustworthy probabilities.

Thresholds minimize c_FN × FN + c_FP × FP over the existing 0.10–0.80 grid. All thresholds are chosen using validation labels. Ratios 1, 2, 5 and 10 illustrate different business priorities; the default 5:1 cost has no empirical company evidence.

## Budget formulation

For customer i, assume risk p_i, contact cost c, value v if a would-be churner is retained, and a common assumed saving probability s conditional on a would-be churner receiving contact:

Expected net value_i = p_i × s × v − c.

With equal costs and additive values, at most floor(B/c) customers fit budget B. Select the highest positive values up to that capacity. Nonpositive opportunities are left unselected; spending the whole budget is not mandatory. Deterministic ID ordering breaks ties. The tests compare this rule with exhaustive subset search on a small instance.

The default values c=5, v=100 and s=0.2 are arbitrary units and assumptions. No treatment outcomes exist in this dataset, so s is not estimated. The model does not measure incremental retention, profit, causal impact or customer lifetime value. Do not substitute MonthlyCharges for lifetime profit.

## Evaluation and monitoring

- Primary seed 42: raw/calibrated reliability, ranking lift at 5/10/20/30% capacity, validation permutation importance and a contact plan.
- Three split seeds: show sensitivity of AUC, Brier and decision thresholds. They overlap and cannot be treated as independent samples for a confidence interval.
- A 300-resample holdout bootstrap gives descriptive conditional intervals for the fixed fitted model. It excludes uncertainty from retraining, model selection and dataset shift.
- Permutation importance uses validation rows and ROC AUC decrease. Correlated features can mask or divide importance. Importance is not a causal reason to contact someone.
- Batch monitoring compares fixed-bin score distributions using smoothed population stability index. A value above 0.2 triggers an illustrative review flag. It is not a statistical proof of drift or a measurement of accuracy without labels. The demonstration compares training and holdout subsets of one static sample, not successive real operating periods.

## Experiment proposal

Before claiming retained customers, run a randomized contact-versus-control experiment within eligible score bands, subject to consent and operational rules. Predefine a churn horizon, intent-to-treat outcome, offer/contact costs, assignment unit and analysis plan. Compare churn between assigned groups and estimate incremental value with uncertainty. Prevent cross-group contamination and monitor complaints and service outcomes. Only after sufficient randomized evidence should heterogeneous treatment-effect estimates guide allocation.

