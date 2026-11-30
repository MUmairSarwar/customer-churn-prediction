"""Reconcile exported decisions against held-out scores and split membership."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def verify(out):
    scores = pd.read_csv(out / 'holdout_scores.csv')
    comparison = pd.read_csv(out / 'calibration_comparison.csv')
    selected = comparison.query('seed == 42 and selected == True').iloc[0]
    brier = ((scores.churn_probability - scores.observed_churn) ** 2).mean()
    assert np.isclose(brier, selected.holdout_brier, atol=1e-12)
    plan = pd.read_csv(out / 'contact_plan.csv')
    assert plan.customerID.is_unique
    assert plan.selected.sum() <= 100
    assert plan.allocated_cost_units.sum() <= 500
    assert (plan.loc[plan.selected, 'assumed_net_value_units'] > 0).all()
    assert np.allclose(plan.assumed_net_value_units, plan.churn_probability * .2 * 100 - 5)
    scenarios = pd.read_csv(out / 'budget_scenarios.csv')
    row = scenarios.query('budget_units == 500 and save_probability == 0.2').iloc[0]
    assert np.isclose(row.assumed_net_value_units, plan.loc[plan.selected, 'assumed_net_value_units'].sum())
    membership = pd.read_csv(out / 'split_membership.csv')
    for _, group in membership.groupby('seed'):
        assert group.customerID.is_unique and len(group) == 7043
    primary = membership.query('seed == 42 and partition == "holdout"')
    assert set(scores.customerID) == set(primary.customerID)
    ranked = scores.sort_values(['churn_probability', 'customerID'], ascending=[False, True])
    for row in pd.read_csv(out / 'capacity_lift.csv').itertuples():
        assert ranked.head(row.customers).observed_churn.sum() == row.churners
    for row in pd.read_csv(out / 'threshold_sensitivity.csv').query('seed == 42').itertuples():
        flagged = scores.churn_probability >= row.threshold
        fn = ((scores.observed_churn == 1) & ~flagged).sum()
        fp = ((scores.observed_churn == 0) & flagged).sum()
        assert fn == row.holdout_false_negatives and fp == row.holdout_false_positives
        assert row.holdout_cost_units == row.missed_churn_cost * fn + fp
    print('Verified probability accounting, budget, split membership, capacity capture and threshold costs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--out', type=Path, default=Path('reports/retention'))
    verify(parser.parse_args().out)
