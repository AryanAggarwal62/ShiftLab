"""Deterministic, stratified data splitting."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from shiftlab.schema import TARGET_COLUMN


def make_historical_splits(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str = TARGET_COLUMN,
) -> dict[str, pd.DataFrame]:
    seed = int(config["project"]["random_seed"])
    split_config = config["splits"]
    historical_train_size = float(split_config["historical_train_size"])
    historical_test_size = float(split_config["historical_test_size"])
    incoming_pool_size = float(split_config["incoming_pool_size"])
    total = historical_train_size + historical_test_size + incoming_pool_size
    if round(total, 6) != 1.0:
        raise ValueError("Historical split fractions must sum to 1.0")

    historical_train, temp = train_test_split(
        df,
        train_size=historical_train_size,
        stratify=df[target],
        random_state=seed,
    )
    incoming_fraction_of_temp = incoming_pool_size / (historical_test_size + incoming_pool_size)
    historical_test, incoming_pool = train_test_split(
        temp,
        test_size=incoming_fraction_of_temp,
        stratify=temp[target],
        random_state=seed + 1,
    )

    return {
        "historical_train": historical_train.reset_index(drop=True),
        "historical_test": historical_test.reset_index(drop=True),
        "incoming_pool": incoming_pool.reset_index(drop=True),
    }


def split_incoming_data(
    shifted_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str = TARGET_COLUMN,
) -> dict[str, pd.DataFrame]:
    seed = int(config["project"]["random_seed"])
    retrain_size = float(config["splits"]["incoming_retrain_size"])
    incoming_retrain, incoming_test = train_test_split(
        shifted_df,
        train_size=retrain_size,
        stratify=shifted_df[target],
        random_state=seed + 2,
    )
    return {
        "incoming_retrain": incoming_retrain.reset_index(drop=True),
        "incoming_test": incoming_test.reset_index(drop=True),
    }


def split_xy(df: pd.DataFrame, *, target: str = TARGET_COLUMN) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=[target]), df[target].astype(int)
