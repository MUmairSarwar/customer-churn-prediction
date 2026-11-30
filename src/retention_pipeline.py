"""Reproducible calibration, capacity and sensitivity study; historical reports preserved."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.churn import load_data, split_features, build_models, choose_cost_threshold, classification_metrics
from src.retention import ScoringBundle, allocate, score_batch, score_monitor


def partitions(x, y, seed):
    train, test, yt, ytest = train_test_split(x, y, test_size=.2, stratify=y, random_state=seed)
    train, valid, yt, yval = train_test_split(train, yt, test_size=.25, stratify=yt, random_state=seed)
    assert not (set(train.index) & set(valid.index) or set(train.index) & set(test.index) or set(valid.index) & set(test.index))
    return train, valid, test, yt, yval, ytest


def run(data_path: Path, out: Path, model_path: Path):
    data = load_data(str(data_path)); x, y = split_features(data)
    out.mkdir(parents=True, exist_ok=True); model_path.parent.mkdir(parents=True, exist_ok=True)
    performance = []; comparisons = []; sensitivities = []; splits = []
    for seed in [42, 7, 2026]:
        xt, xv, xs, yt, yv, ys = partitions(x, y, seed)
        for name, frame in [('train', xt), ('validation', xv), ('holdout', xs)]:
            splits.extend({'seed': seed, 'partition': name, 'customerID': data.loc[i, 'customerID']} for i in frame.index)
        fitted = {}; aucs = {}
        for name, model in build_models(x).items():
            model.fit(xt, yt); fitted[name] = model
            aucs[name] = roc_auc_score(yv, model.predict_proba(xv)[:, 1])
        selected_name = max(aucs, key=aucs.get); raw = fitted[selected_name]
        # Every fold fits its own preprocessing; validation/holdout never fit the calibrator.
        calibrated = CalibratedClassifierCV(clone(raw), method='sigmoid',
            cv=StratifiedKFold(5, shuffle=True, random_state=seed), ensemble=True)
        calibrated.fit(xt, yt)
        variants = {'raw': raw, 'sigmoid_cv': calibrated}
        val_brier = {name: brier_score_loss(yv, model.predict_proba(xv)[:, 1]) for name, model in variants.items()}
        chosen = min(val_brier, key=val_brier.get); model = variants[chosen]
        pv = model.predict_proba(xv)[:, 1]; ps = model.predict_proba(xs)[:, 1]
        threshold = choose_cost_threshold(yv, pv)
        for name, candidate in variants.items():
            pm = candidate.predict_proba(xs)[:, 1]
            comparisons.append(dict(seed=seed, model=selected_name, probability_method=name,
                validation_brier=val_brier[name], holdout_brier=brier_score_loss(ys, pm),
                holdout_roc_auc=roc_auc_score(ys, pm), selected=name == chosen))
        performance.append(dict(seed=seed, model=selected_name, probability_method=chosen,
            threshold=threshold.threshold, **classification_metrics(ys, ps, threshold.threshold)))
        for ratio in [1, 2, 5, 10]:
            t = choose_cost_threshold(yv, pv, false_negative_cost=ratio)
            pred = ps >= t.threshold
            fn = int(((ys == 1) & ~pred).sum()); fp = int(((ys == 0) & pred).sum())
            sensitivities.append(dict(seed=seed, missed_churn_cost=ratio, threshold=t.threshold,
                holdout_false_negatives=fn, holdout_false_positives=fp, holdout_cost_units=ratio * fn + fp))
        if seed == 42:
            bundle = ScoringBundle(model, x.columns.tolist(), x.select_dtypes('number').columns.tolist(),
                threshold.threshold, model.predict_proba(xt)[:, 1].tolist(), selected_name + '/' + chosen)
            batch = data.loc[xs.index].drop(columns='Churn')
            scored = score_batch(batch, bundle)
            scored['observed_churn'] = ys.to_numpy()
            scored['raw_probability'] = raw.predict_proba(xs)[:, 1]
            scored.to_csv(out / 'holdout_scores.csv', index=False)
            plans = []
            for budget in [250, 500, 1000]:
                for saved in [.1, .2, .4]:
                    plan = allocate(scored.drop(columns=['observed_churn', 'raw_probability']), budget=budget, save_probability=saved)
                    plans.append(dict(budget_units=budget, save_probability=saved,
                        selected=int(plan.selected.sum()), spend_units=float(plan.allocated_cost_units.sum()),
                        assumed_net_value_units=float(plan.loc[plan.selected, 'assumed_net_value_units'].sum())))
            pd.DataFrame(plans).to_csv(out / 'budget_scenarios.csv', index=False)
            allocate(scored.drop(columns=['observed_churn', 'raw_probability'])).to_csv(out / 'contact_plan.csv', index=False)
            # Fixed-capacity ranking diagnostics use labels only after scoring and ranking.
            rank = scored.sort_values(['churn_probability', 'customerID'], ascending=[False, True])
            lift = []
            for fraction in [.05, .1, .2, .3]:
                n = int(np.ceil(len(rank) * fraction)); head = rank.head(n)
                lift.append(dict(contact_fraction=fraction, customers=n,
                    churners=int(head.observed_churn.sum()), precision=float(head.observed_churn.mean()),
                    recall=float(head.observed_churn.sum() / rank.observed_churn.sum()),
                    lift=float(head.observed_churn.mean() / rank.observed_churn.mean())))
            pd.DataFrame(lift).to_csv(out / 'capacity_lift.csv', index=False)
            # Explanations use validation, not holdout-driven feature selection.
            importance = permutation_importance(model, xv, yv, scoring='roc_auc', n_repeats=3, random_state=42)
            pd.DataFrame({'feature': x.columns, 'auc_drop_mean': importance.importances_mean,
                          'auc_drop_std': importance.importances_std}).sort_values('auc_drop_mean', ascending=False).to_csv(out / 'validation_importance.csv', index=False)
            rng = np.random.default_rng(42); bootstrap = []
            for _ in range(300):
                idx = rng.integers(0, len(ys), len(ys)); labels = ys.to_numpy()[idx]
                if len(np.unique(labels)) == 2:
                    bootstrap.append([roc_auc_score(labels, ps[idx]), brier_score_loss(labels, ps[idx])])
            bounds = np.quantile(bootstrap, [.025, .975], axis=0)
            audit = {'score_monitor': score_monitor(bundle.reference_scores, ps),
                'bootstrap_conditional_95': {'roc_auc': bounds[:, 0].tolist(), 'brier': bounds[:, 1].tolist()},
                'bootstrap_scope': 'Fixed fitted model and fixed holdout; not training uncertainty',
                'split_sizes': {'train': len(xt), 'validation': len(xv), 'holdout': len(xs)}}
            (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
            joblib.dump(bundle, model_path)
            restored = joblib.load(model_path)
            np.testing.assert_allclose(score_batch(batch, restored).churn_probability, ps)
            figure(scored, out)
    pd.DataFrame(performance).to_csv(out / 'split_sensitivity.csv', index=False)
    pd.DataFrame(comparisons).to_csv(out / 'calibration_comparison.csv', index=False)
    pd.DataFrame(sensitivities).to_csv(out / 'threshold_sensitivity.csv', index=False)
    pd.DataFrame(splits).to_csv(out / 'split_membership.csv', index=False)
    manifest = {'dataset_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'rows': len(data), 'seeds': [42, 7, 2026], 'calibration': '5-fold stratified sigmoid on training only',
        'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib', 'matplotlib']},
        'retention_assumptions': {'contact_cost_units': 5, 'retained_value_units': 100,
            'save_probability': [.1, .2, .4], 'meaning': 'hypothetical; no treatment data or measured uplift'},
        'holdout_status': 'same public dataset; previous results already observed, not a fresh external validation'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    primary = performance[0]
    comparison = pd.read_csv(out / 'calibration_comparison.csv')
    raw_brier = comparison.query("seed == 42 and probability_method == 'raw'").holdout_brier.iloc[0]
    cap = pd.read_csv(out / 'capacity_lift.csv').query('contact_fraction == 0.2').iloc[0]
    plan = pd.read_csv(out / 'budget_scenarios.csv').query('budget_units == 500 and save_probability == 0.2').iloc[0]
    lines = ['# Customer retention: executive review', '',
        'Independent public-sample study. No customer was contacted; no actual retention or savings are measured.', '',
        '## Verified findings', '',
        f'- Primary holdout: {len(scored):,} customers; calibrated Brier {primary["brier_score"]:.6f} versus raw {raw_brier:.6f}. Lower is better.',
        f'- Primary ROC AUC {primary["roc_auc"]:.6f}; validation-selected 5:1 threshold {primary["threshold"]:.2f}.',
        f'- Top 20% capacity: {int(cap.customers)} customers contain {int(cap.churners)} observed churners, capturing {cap.recall:.1%} of holdout churners at {cap.precision:.1%} precision and {cap.lift:.2f}x lift.',
        f'- Default hypothetical scenario: {int(plan.selected)} contacts, {plan.spend_units:.0f} cost units and {plan.assumed_net_value_units:.2f} assumed net value units. This is a formula under assumed effectiveness, not an achieved return.', '',
        '| Split seed | ROC AUC | Brier | Threshold |', '|---|---:|---:|---:|']
    for row in performance:
        lines.append(f'| {row["seed"]} | {row["roc_auc"]:.6f} | {row["brier_score"]:.6f} | {row["threshold"]:.2f} |')
    lines += ['', '## Decision', '',
        'Use calibrated probabilities for a controlled retention-planning trial, with capacity and scenario assumptions visible. Do not infer intervention benefit from churn risk alone. Confirm costs and treatment response in a randomized experiment before operational allocation.', '',
        '## Limitations', '',
        'The IBM sample has no timestamped production horizon or retention treatment outcomes. Splits overlap, bootstrap intervals condition on one model, and the existing public holdout is not new external evidence. Score PSI compares static subsets rather than live periods. No causal, fairness, production or financial-performance guarantee is claimed.']
    (out / 'executive_summary.md').write_text('\n'.join(lines) + '\n')
    print(pd.DataFrame(performance).to_string(index=False))


def figure(scores, out):
    plt.rcParams['svg.hashsalt'] = 'churn-retention'
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for col, label in [('raw_probability', 'Raw weighted model'), ('churn_probability', 'Validation-selected probabilities')]:
        observed, mean = calibration_curve(scores.observed_churn, scores[col], n_bins=10, strategy='quantile')
        axes[0].plot(mean, observed, 'o-', label=label)
    axes[0].plot([0, 1], [0, 1], '--', color='grey'); axes[0].legend(fontsize=8)
    axes[0].set(title='Probability reliability: seed 42 holdout', xlabel='Mean prediction', ylabel='Observed churn rate')
    lift = pd.read_csv(out / 'capacity_lift.csv')
    axes[1].plot(lift.contact_fraction * 100, lift.recall * 100, 'o-', label='Model-ranked list')
    axes[1].plot(lift.contact_fraction * 100, lift.contact_fraction * 100, '--', label='Random expectation')
    axes[1].set(title='Capacity trade-off (not retained customers)', xlabel='Customers contacted (%)', ylabel='Observed churners captured (%)')
    axes[1].legend(fontsize=8)
    fig.savefig(out / 'dashboard.svg', metadata={'Date': None}); fig.savefig(out / 'dashboard.png', dpi=140)
    plt.close(fig)
    p = out / 'dashboard.svg'; p.write_text('\n'.join(s.rstrip() for s in p.read_text().splitlines()) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/telco_customer_churn.csv'))
    parser.add_argument('--out', type=Path, default=Path('reports/retention'))
    parser.add_argument('--model', type=Path, default=Path('models/retention.joblib'))
    args = parser.parse_args(); run(args.data, args.out, args.model)


if __name__ == '__main__':
    main()
