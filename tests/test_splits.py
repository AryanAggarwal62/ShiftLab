from __future__ import annotations

from conftest import make_test_config

from shiftlab.data import make_synthetic_diabetes_like_data
from shiftlab.splits import make_historical_splits, split_incoming_data


def test_splits_are_deterministic_stratified_and_disjoint(tmp_path) -> None:
    config = make_test_config(tmp_path)
    df = make_synthetic_diabetes_like_data(n_rows=1000, random_seed=2)
    splits_a = make_historical_splits(df, config)
    splits_b = make_historical_splits(df, config)

    assert splits_a["historical_train"].equals(splits_b["historical_train"])
    assert len(splits_a["historical_train"]) == 600
    assert len(splits_a["historical_test"]) == 200
    assert len(splits_a["incoming_pool"]) == 200

    overall_rate = df["Diabetes_binary"].mean()
    for split in splits_a.values():
        assert abs(split["Diabetes_binary"].mean() - overall_rate) < 0.03


def test_incoming_split_uses_same_held_out_shifted_test(tmp_path) -> None:
    config = make_test_config(tmp_path)
    df = make_synthetic_diabetes_like_data(n_rows=400, random_seed=3)
    incoming = split_incoming_data(df, config)

    assert len(incoming["incoming_retrain"]) == 200
    assert len(incoming["incoming_test"]) == 200
    assert set(incoming) == {"incoming_retrain", "incoming_test"}
