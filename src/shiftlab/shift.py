"""Controlled incoming-data shift simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from shiftlab.schema import TARGET_COLUMN, ShiftScenario, dataclass_to_dict


def build_default_scenario(config: dict[str, Any]) -> ShiftScenario:
    shift_config = config["shift"]
    return ShiftScenario(
        name=shift_config["name"],
        description=shift_config["description"],
        feature_rules=shift_config.get("feature_mutation_rates", {}),
        missingness_rules=shift_config.get("missingness_rates", {}),
        sampling_rules={
            "positive_multiplier": shift_config.get("positive_multiplier", 1.0),
            "older_age_min": shift_config.get("older_age_min", 10),
            "high_bmi_min": shift_config.get("high_bmi_min", 30),
            "high_gen_health_min": shift_config.get("high_gen_health_min", 4),
            "age_multiplier": shift_config.get("age_multiplier", 1.0),
            "bmi_multiplier": shift_config.get("bmi_multiplier", 1.0),
            "high_bp_multiplier": shift_config.get("high_bp_multiplier", 1.0),
            "poor_health_multiplier": shift_config.get("poor_health_multiplier", 1.0),
            "measurement_suppression_rate": shift_config.get("measurement_suppression_rate", 0.0),
        },
        random_seed=int(config["project"]["random_seed"]),
    )


def simulate_shift(
    incoming_pool: pd.DataFrame,
    scenario: ShiftScenario,
    *,
    target: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create an incoming batch that is older, higher-risk, and messier."""
    rng = np.random.default_rng(scenario.random_seed + 10)
    weights = np.ones(len(incoming_pool), dtype=float)
    rules = scenario.sampling_rules

    if "Age" in incoming_pool.columns:
        weights *= np.where(
            incoming_pool["Age"] >= float(rules["older_age_min"]),
            float(rules["age_multiplier"]),
            1.0,
        )
    if "BMI" in incoming_pool.columns:
        weights *= np.where(
            incoming_pool["BMI"] >= float(rules["high_bmi_min"]),
            float(rules["bmi_multiplier"]),
            1.0,
        )
    if "HighBP" in incoming_pool.columns:
        weights *= np.where(incoming_pool["HighBP"] == 1, float(rules["high_bp_multiplier"]), 1.0)
    if "GenHlth" in incoming_pool.columns:
        weights *= np.where(
            incoming_pool["GenHlth"] >= float(rules["high_gen_health_min"]),
            float(rules["poor_health_multiplier"]),
            1.0,
        )
    weights *= np.where(incoming_pool[target] == 1, float(rules["positive_multiplier"]), 1.0)
    weights = weights / weights.sum()

    sampled_indexes = rng.choice(incoming_pool.index.to_numpy(), size=len(incoming_pool), replace=True, p=weights)
    shifted = incoming_pool.loc[sampled_indexes].reset_index(drop=True).copy()
    before = _profile(incoming_pool, target)

    mutation_rates = scenario.feature_rules
    if "HighBP" in shifted.columns and "HighBP" in mutation_rates:
        mask = rng.random(len(shifted)) < float(mutation_rates["HighBP"])
        shifted.loc[mask, "HighBP"] = 1
    if "HighChol" in shifted.columns and "HighChol" in mutation_rates:
        mask = rng.random(len(shifted)) < float(mutation_rates["HighChol"])
        shifted.loc[mask, "HighChol"] = 1
    if "GenHlth" in shifted.columns and "GenHlth" in mutation_rates:
        mask = rng.random(len(shifted)) < float(mutation_rates["GenHlth"])
        shifted.loc[mask, "GenHlth"] = np.maximum(
            shifted.loc[mask, "GenHlth"].fillna(3),
            rng.choice([4, 5], size=int(mask.sum()), p=[0.7, 0.3]),
        )
    if "BMI" in shifted.columns and "BMI" in mutation_rates:
        mask = rng.random(len(shifted)) < float(mutation_rates["BMI"])
        shifted.loc[mask, "BMI"] = np.clip(
            shifted.loc[mask, "BMI"].fillna(30) + rng.integers(3, 9, size=int(mask.sum())),
            10,
            80,
        )

    suppression_rate = float(rules.get("measurement_suppression_rate", 0.0))
    suppressed_count = 0
    if suppression_rate > 0 and target in shifted.columns:
        suppressed_mask = (shifted[target] == 1) & (rng.random(len(shifted)) < suppression_rate)
        suppressed_count = int(suppressed_mask.sum())
        for column in ["BMI", "GenHlth", "PhysHlth"]:
            if column in shifted.columns:
                shifted.loc[suppressed_mask, column] = np.nan
        for column in ["HighBP", "HighChol"]:
            if column in shifted.columns:
                shifted.loc[suppressed_mask, column] = 0

    for column, rate in scenario.missingness_rules.items():
        if column not in shifted.columns:
            continue
        mask = rng.random(len(shifted)) < float(rate)
        shifted.loc[mask, column] = np.nan

    after = _profile(shifted, target)
    summary = {
        "scenario": dataclass_to_dict(scenario),
        "rows": int(len(shifted)),
        "before": before,
        "after": after,
        "suppressed_positive_measurements": suppressed_count,
        "summary_text": [
            f"Positive class prevalence changed from {before['target_prevalence']:.1%} to {after['target_prevalence']:.1%}.",
            f"Mean age bucket changed from {before.get('Age_mean', 0):.2f} to {after.get('Age_mean', 0):.2f}.",
            f"Mean BMI changed from {before.get('BMI_mean', 0):.2f} to {after.get('BMI_mean', 0):.2f}.",
            f"Risk indicators were under-recorded for {suppressed_count} positive incoming cases.",
        ],
    }
    return shifted, summary


def _profile(df: pd.DataFrame, target: str) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "target_prevalence": float(df[target].mean()) if target in df.columns else None,
        "missing_rates": df.isna().mean().round(4).to_dict(),
    }
    for column in ["Age", "BMI", "HighBP", "HighChol", "GenHlth", "PhysHlth"]:
        if column in df.columns:
            profile[f"{column}_mean"] = float(pd.to_numeric(df[column], errors="coerce").mean())
    return profile
