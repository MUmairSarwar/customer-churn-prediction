import itertools
import numpy as np
import pandas as pd
import pytest
from src.churn import load_data, choose_cost_threshold, build_models
from src.retention import ScoringBundle, allocate, score_batch, score_monitor
from src.retention_pipeline import partitions


def scores():
    return pd.DataFrame({'customerID': ['c', 'b', 'a', 'd'], 'churn_probability': [.9, .5, .5, .1]})


def test_allocation_matches_exhaustive_optimum():
    s = scores(); plan = allocate(s, budget=10)
    vals = s.churn_probability.to_numpy() * .2 * 100 - 5
    possible = [sum(vals[i] for i in comb) for k in range(3) for comb in itertools.combinations(range(4), k)]
    assert plan.loc[plan.selected, 'assumed_net_value_units'].sum() == max(possible)
    assert plan.allocated_cost_units.sum() <= 10
    assert plan.loc[plan.selected, 'customerID'].tolist() == ['c', 'a']


def test_zero_budget_and_zero_save_probability_select_nobody():
    assert not allocate(scores(), budget=0).selected.any()
    assert not allocate(scores(), save_probability=0).selected.any()


@pytest.mark.parametrize('kw', [{'budget': -1}, {'budget': np.inf}, {'contact_cost': 0}, {'save_probability': 1.1}, {'retained_value': -2}])
def test_invalid_scenarios(kw):
    with pytest.raises(ValueError): allocate(scores(), **kw)


@pytest.mark.parametrize('p', [[np.nan], [1.1], [], [[.5]]])
def test_invalid_threshold_probabilities(p):
    with pytest.raises(ValueError): choose_cost_threshold(np.ones(len(p)), np.array(p))


def test_invalid_costs_and_lengths():
    with pytest.raises(ValueError): choose_cost_threshold([0], np.array([.5]), false_negative_cost=-1)
    with pytest.raises(ValueError): choose_cost_threshold([0, 1], np.array([.5]))


def test_duplicate_customer_ids_rejected(tmp_path):
    path = tmp_path / 'data.csv'
    pd.DataFrame({'customerID': ['A', 'A'], 'Churn': ['Yes', 'No'], 'tenure': [1, 2],
        'MonthlyCharges': [10, 20], 'TotalCharges': [10, 40]}).to_csv(path, index=False)
    with pytest.raises(ValueError): load_data(str(path))


def test_batch_schema_labels_and_serialization(tmp_path):
    import joblib
    x = pd.DataFrame({'tenure': np.arange(40), 'Contract': ['Monthly', 'Yearly'] * 20})
    y = np.array([0, 1] * 20)
    model = build_models(x)['Logistic regression'].fit(x, y)
    bundle = ScoringBundle(model, x.columns.tolist(), ['tenure'], .5, [.2, .8], 'test')
    frame = x.assign(customerID=[str(i) for i in range(40)], Churn=0)
    first = score_batch(frame, bundle)
    frame.Churn = 1
    pd.testing.assert_frame_equal(first, score_batch(frame, bundle))
    joblib.dump(bundle, tmp_path / 'bundle.joblib')
    pd.testing.assert_frame_equal(first, score_batch(frame, joblib.load(tmp_path / 'bundle.joblib')))
    with pytest.raises(ValueError): score_batch(frame.drop(columns='tenure'), bundle)
    with pytest.raises(ValueError): score_batch(frame.assign(extra=1), bundle)
    frame.loc[0, 'customerID'] = frame.loc[1, 'customerID']
    with pytest.raises(ValueError): score_batch(frame, bundle)


def test_training_partitions_disjoint_and_reproducible():
    x = pd.DataFrame({'x': range(100)}); y = pd.Series([0, 1] * 50)
    a = partitions(x, y, 42); b = partitions(x, y, 42)
    assert sum(len(f) for f in a[:3]) == 100
    for left, right in zip(a, b): assert left.index.equals(right.index)


def test_score_monitor_detects_large_shift():
    reference = np.linspace(.01, .99, 1000)
    assert score_monitor(reference, reference)['score_psi'] == 0
    assert score_monitor(reference, np.full(1000, .99))['review_required']
