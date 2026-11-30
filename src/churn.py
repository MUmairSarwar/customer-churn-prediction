from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "Churn"
ID_COLUMN = "customerID"


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    cost: int


def load_data(path: str) -> pd.DataFrame:
    """Load and validate the IBM Telco Customer Churn sample."""
    data = pd.read_csv(path)
    required = {ID_COLUMN, TARGET, "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data.empty or data[ID_COLUMN].isna().any() or data[ID_COLUMN].duplicated().any() or data[ID_COLUMN].astype(str).str.strip().eq("").any():
        raise ValueError("Nonempty data with unique customer IDs required")
    data = data.copy()
    for column in ("tenure", "MonthlyCharges", "TotalCharges"):
        data[column] = pd.to_numeric(data[column].replace(r"^\s*$", np.nan, regex=True), errors="raise")
        if np.isinf(data[column].to_numpy(dtype=float)).any() or (data[column].dropna() < 0).any():
            raise ValueError(f"Invalid nonnegative numeric values in {column}")
    data[TARGET] = data[TARGET].map({"No": 0, "Yes": 1})
    if data[TARGET].isna().any():
        raise ValueError("Churn must contain only 'Yes' or 'No'.")
    return data


def split_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return data.drop(columns=[TARGET, ID_COLUMN]), data[TARGET].astype(int)


def build_models(features: pd.DataFrame) -> dict[str, Pipeline]:
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ]
    )
    return {
        "Logistic regression": Pipeline([("preprocessor", preprocessor), ("model", LogisticRegression(class_weight="balanced", max_iter=2_000, random_state=42))]),
        "Random forest": Pipeline([("preprocessor", clone(preprocessor)), ("model", RandomForestClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1))]),
    }


def choose_cost_threshold(y_true, probabilities: np.ndarray, false_negative_cost: int = 5, false_positive_cost: int = 1) -> ThresholdResult:
    """Return the threshold in 0.10, 0.11, ..., 0.80 with the lowest total cost.

    Cost is ``false_negative_cost * FN + false_positive_cost * FP``. Because the
    comparison is strict, ties keep the lowest threshold.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(y_true)
    if probabilities.ndim != 1 or not len(probabilities) or labels.shape != probabilities.shape:
        raise ValueError("Aligned nonempty label and probability vectors required")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary labels and finite probabilities in [0, 1] required")
    if any(isinstance(c, bool) or not isinstance(c, (int, np.integer)) or c < 0 for c in (false_negative_cost, false_positive_cost)):
        raise ValueError("Nonnegative integer error costs required")
    best = ThresholdResult(threshold=0.10, cost=len(y_true) * max(false_negative_cost, false_positive_cost) + 1)
    y_array = np.asarray(y_true)
    for step in range(10, 81):
        threshold = step / 100
        predictions = (probabilities >= threshold).astype(int)
        false_negatives = int(((y_array == 1) & (predictions == 0)).sum())
        false_positives = int(((y_array == 0) & (predictions == 1)).sum())
        cost = false_negatives * false_negative_cost + false_positives * false_positive_cost
        if cost < best.cost:
            best = ThresholdResult(threshold, cost)
    return best


def classification_metrics(y_true, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }
