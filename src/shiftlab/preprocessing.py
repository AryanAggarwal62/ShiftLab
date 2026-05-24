"""Preprocessing pipeline construction."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from shiftlab.schema import BINARY_FEATURES, TARGET_COLUMN, feature_columns


def infer_feature_groups(df: pd.DataFrame, target: str = TARGET_COLUMN) -> dict[str, list[str]]:
    features = feature_columns(df.columns, target=target)
    binary = [column for column in features if column in BINARY_FEATURES]
    numeric = [column for column in features if column not in binary]
    return {"binary": binary, "numeric": numeric}


def build_preprocessor(feature_groups: dict[str, list[str]]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, feature_groups["numeric"]),
            ("binary", binary_pipeline, feature_groups["binary"]),
        ],
        remainder="drop",
    )
