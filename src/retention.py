"""Validated batch scoring and hypothetical equal-cost retention allocation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ScoringBundle:
    model: object
    features: list[str]
    numeric: list[str]
    threshold: float
    reference_scores: list[float]
    model_name: str


def validate_probabilities(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Nonempty finite probability vector in [0, 1] required')
    return p


def prepare_batch(frame: pd.DataFrame, bundle: ScoringBundle) -> pd.DataFrame:
    required = {'customerID', *bundle.features}
    missing = required - set(frame.columns)
    extra = set(frame.columns) - required - {'Churn'}
    if frame.empty or missing or extra:
        raise ValueError(f'Invalid batch schema: missing={sorted(missing)}, extra={sorted(extra)}')
    ids = frame['customerID']
    if ids.isna().any() or ids.astype(str).str.strip().eq('').any() or ids.duplicated().any():
        raise ValueError('Unique nonempty customer IDs required')
    x = frame[bundle.features].copy()
    for col in bundle.numeric:
        cleaned = x[col].replace(r'^\s*$', np.nan, regex=True)
        x[col] = pd.to_numeric(cleaned, errors='raise')
        if np.isinf(x[col].to_numpy(dtype=float)).any():
            raise ValueError(f'Infinite numeric values in {col}')
        if col in ('tenure', 'MonthlyCharges', 'TotalCharges') and (x[col].dropna() < 0).any():
            raise ValueError(f'Negative values in {col}')
    return x


def score_batch(frame: pd.DataFrame, bundle: ScoringBundle) -> pd.DataFrame:
    x = prepare_batch(frame, bundle)
    p = validate_probabilities(bundle.model.predict_proba(x)[:, 1])
    return pd.DataFrame({'customerID': frame.customerID.to_numpy(), 'churn_probability': p,
                         'cost_rule_flag': (p >= bundle.threshold).astype(int)})


def allocate(scores: pd.DataFrame, budget: float = 500, contact_cost: float = 5,
             retained_value: float = 100, save_probability: float = .2) -> pd.DataFrame:
    """Maximize assumed additive value under equal contact costs and a budget.

    p(churn) * assumed P(saved | would churn, contact) * value - contact cost.
    This is not estimated treatment uplift or achieved commercial value.
    """
    if not all(np.isfinite(v) for v in [budget, contact_cost, retained_value, save_probability]):
        raise ValueError('Finite scenario assumptions required')
    if budget < 0 or contact_cost <= 0 or retained_value < 0 or not 0 <= save_probability <= 1:
        raise ValueError('Invalid retention assumptions')
    if not {'customerID', 'churn_probability'}.issubset(scores.columns):
        raise ValueError('Customer IDs and churn probabilities required')
    if scores.customerID.isna().any() or scores.customerID.astype(str).str.strip().eq('').any() or scores.customerID.duplicated().any():
        raise ValueError('Unique customer IDs required')
    p = validate_probabilities(scores.churn_probability)
    result = scores.copy()
    result['assumed_net_value_units'] = p * save_probability * retained_value - contact_cost
    result = result.sort_values(['assumed_net_value_units', 'customerID'], ascending=[False, True], kind='stable')
    result['priority_rank'] = np.arange(1, len(result) + 1)
    capacity = int(np.floor(budget / contact_cost))
    result['selected'] = ((result.priority_rank <= capacity) & (result.assumed_net_value_units > 0))
    result['allocated_cost_units'] = result.selected.astype(int) * contact_cost
    if result.allocated_cost_units.sum() > budget + 1e-9:
        raise AssertionError('Budget exceeded')
    return result


def score_monitor(reference, current, bins: int = 10) -> dict:
    reference = validate_probabilities(reference)
    current = validate_probabilities(current)
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError('At least two fixed probability bins required')
    edges = np.linspace(0, 1, bins + 1)
    a = np.histogram(reference, edges)[0].astype(float) + .5
    b = np.histogram(current, edges)[0].astype(float) + .5
    a /= a.sum(); b /= b.sum()
    psi = float(np.sum((b - a) * np.log(b / a)))
    return {'reference_rows': len(reference), 'batch_rows': len(current), 'score_psi': psi,
            'reference_mean_score': float(reference.mean()), 'batch_mean_score': float(current.mean()),
            'review_required': psi > .2,
            'interpretation': 'Illustrative score-distribution review, not proof of drift or performance loss'}
