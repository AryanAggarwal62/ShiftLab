"""Shared data contracts and validation helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

TARGET_COLUMN = "Diabetes_binary"
ID_COLUMNS = {"ID"}

BINARY_FEATURES = {
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
}

RANGE_CONSTRAINTS: dict[str, tuple[float, float]] = {
    "Diabetes_binary": (0, 1),
    "BMI": (10, 80),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}


@dataclass(frozen=True)
class ShiftScenario:
    name: str
    description: str
    feature_rules: dict[str, Any]
    missingness_rules: dict[str, float]
    sampling_rules: dict[str, Any]
    random_seed: int


@dataclass(frozen=True)
class MetricReport:
    accuracy: float
    precision: float
    recall: float
    f1: float
    fbeta_2: float
    auroc: float
    average_precision: float
    brier_score: float
    confusion_matrix: dict[str, int]
    threshold: float


DriftLevel = Literal["none", "low", "medium", "high"]


@dataclass(frozen=True)
class FeatureDriftResult:
    feature: str
    feature_type: str
    psi: float | None
    ks_statistic: float | None
    js_divergence: float | None
    missing_rate_reference: float
    missing_rate_incoming: float
    missing_rate_delta: float
    drift_level: DriftLevel
    drift_detected: bool


RecommendationAction = Literal[
    "keep_original",
    "monitor",
    "retrain_candidate",
    "promote_retrained",
]


@dataclass(frozen=True)
class Recommendation:
    action: RecommendationAction
    reasons: list[str]
    metric_drops: dict[str, float]
    drift_summary: dict[str, Any]


def dataclass_to_dict(value: Any) -> dict[str, Any]:
    """Convert a dataclass to a JSON-safe dictionary."""
    return json_safe(asdict(value))


def json_safe(value: Any) -> Any:
    """Convert numpy and pandas scalar values into JSON-serializable values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if pd.isna(value) and not isinstance(value, bool | int | str):
        return None
    return value


def feature_columns(columns: list[str] | pd.Index, target: str = TARGET_COLUMN) -> list[str]:
    """Return model feature columns, excluding target and ID-like fields."""
    return [column for column in columns if column != target and column not in ID_COLUMNS]


def validate_dataset(
    df: pd.DataFrame,
    *,
    target: str = TARGET_COLUMN,
    strict: bool = True,
) -> list[str]:
    """Validate core ShiftLab dataset assumptions.

    In strict mode invalid values raise ValueError. In non-strict mode the
    problems are returned so a cleaning step can document them.
    """
    problems: list[str] = []
    if target not in df.columns:
        problems.append(f"Missing target column: {target}")
    else:
        target_values = set(df[target].dropna().unique().tolist())
        if not target_values.issubset({0, 1}):
            problems.append(f"Target must be binary 0/1, found: {sorted(target_values)}")

    for column in BINARY_FEATURES.intersection(df.columns):
        values = set(df[column].dropna().unique().tolist())
        if not values.issubset({0, 1}):
            problems.append(f"{column} must be binary 0/1, found: {sorted(values)}")

    for column, (minimum, maximum) in RANGE_CONSTRAINTS.items():
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        invalid = values.notna() & ((values < minimum) | (values > maximum))
        if invalid.any():
            problems.append(
                f"{column} has {int(invalid.sum())} values outside [{minimum}, {maximum}]"
            )

    if strict and problems:
        raise ValueError("; ".join(problems))
    return problems
