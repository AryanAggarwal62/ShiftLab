"""Model training and model artifact helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from shiftlab.metrics import compute_metric_report, select_threshold
from shiftlab.preprocessing import build_preprocessor, infer_feature_groups
from shiftlab.schema import TARGET_COLUMN, feature_columns
from shiftlab.splits import split_xy


def train_model_bundle(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str = TARGET_COLUMN,
    model_name: str = "original",
) -> dict[str, Any]:
    """Fit the sklearn preprocessing and logistic regression pipeline."""
    seed = int(config["project"]["random_seed"])
    model_config = config["model"]
    train_df, validation_df = train_test_split(
        df,
        test_size=float(model_config["validation_size"]),
        stratify=df[target],
        random_state=seed,
    )
    X_train, y_train = split_xy(train_df, target=target)
    X_validation, y_validation = split_xy(validation_df, target=target)
    groups = infer_feature_groups(df, target=target)
    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(groups)),
            (
                "model",
                LogisticRegression(
                    class_weight=model_config.get("class_weight", "balanced"),
                    max_iter=int(model_config.get("max_iter", 2000)),
                    solver="liblinear",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    validation_proba = pipeline.predict_proba(X_validation)[:, 1]
    threshold = select_threshold(
        y_validation,
        validation_proba,
        beta=float(model_config.get("threshold_beta", 2.0)),
    )
    validation_metrics = compute_metric_report(
        y_validation,
        validation_proba,
        threshold=threshold,
    )
    return {
        "name": model_name,
        "pipeline": pipeline,
        "threshold": threshold,
        "feature_columns": feature_columns(df.columns, target=target),
        "feature_groups": groups,
        "target": target,
        "trained_at": datetime.now(UTC).isoformat(),
        "validation_metrics": validation_metrics,
        "model_type": "LogisticRegression(class_weight=balanced)",
    }


def predict_proba(bundle: dict[str, Any], X: pd.DataFrame) -> pd.Series:
    columns = bundle["feature_columns"]
    return pd.Series(bundle["pipeline"].predict_proba(X[columns])[:, 1], index=X.index)


def evaluate_bundle(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    *,
    target: str = TARGET_COLUMN,
) -> Any:
    X, y = split_xy(df, target=target)
    y_proba = predict_proba(bundle, X)
    return compute_metric_report(y, y_proba.to_numpy(), threshold=float(bundle["threshold"]))


def save_model_bundle(bundle: dict[str, Any], path: str) -> None:
    joblib.dump(bundle, path)


def load_model_bundle(path: str) -> dict[str, Any]:
    return joblib.load(path)
