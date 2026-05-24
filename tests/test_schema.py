from __future__ import annotations

import pytest

from shiftlab.data import make_synthetic_diabetes_like_data
from shiftlab.schema import validate_dataset


def test_schema_rejects_invalid_target_values() -> None:
    df = make_synthetic_diabetes_like_data(n_rows=100, random_seed=1)
    df.loc[0, "Diabetes_binary"] = 2

    with pytest.raises(ValueError, match="Target must be binary"):
        validate_dataset(df, strict=True)


def test_schema_rejects_impossible_feature_ranges() -> None:
    df = make_synthetic_diabetes_like_data(n_rows=100, random_seed=1)
    df.loc[0, "BMI"] = 999

    with pytest.raises(ValueError, match="BMI"):
        validate_dataset(df, strict=True)
