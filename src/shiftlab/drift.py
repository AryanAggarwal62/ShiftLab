"""Feature, missingness, and target drift detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from shiftlab.preprocessing import infer_feature_groups
from shiftlab.schema import TARGET_COLUMN, FeatureDriftResult, dataclass_to_dict, feature_columns


def build_drift_report(
    reference_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str = TARGET_COLUMN,
) -> dict[str, Any]:
    groups = infer_feature_groups(reference_df, target=target)
    numeric_features = set(groups["numeric"])
    thresholds = config["drift"]
    results: list[FeatureDriftResult] = []
    explanations: list[str] = []

    for feature in feature_columns(reference_df.columns, target=target):
        reference = reference_df[feature]
        incoming = incoming_df[feature]
        feature_type = "numeric" if feature in numeric_features else "categorical"
        missing_reference = float(reference.isna().mean())
        missing_incoming = float(incoming.isna().mean())
        missing_delta = float(missing_incoming - missing_reference)
        psi = None
        ks_statistic = None
        js_divergence = None

        if feature_type == "numeric":
            psi = population_stability_index(reference, incoming)
            ks_statistic = safe_ks(reference, incoming)
        else:
            js_divergence = categorical_js(reference, incoming)

        level = drift_level(
            psi=psi,
            js=js_divergence,
            missing_delta=missing_delta,
            thresholds=thresholds,
        )
        detected = level in {"medium", "high"}
        result = FeatureDriftResult(
            feature=feature,
            feature_type=feature_type,
            psi=psi,
            ks_statistic=ks_statistic,
            js_divergence=js_divergence,
            missing_rate_reference=missing_reference,
            missing_rate_incoming=missing_incoming,
            missing_rate_delta=missing_delta,
            drift_level=level,
            drift_detected=detected,
        )
        results.append(result)
        if detected:
            explanations.append(explain_feature_drift(result))

    result_dicts = [dataclass_to_dict(result) for result in results]
    result_dicts.sort(key=_feature_sort_key, reverse=True)
    detected_count = sum(1 for result in result_dicts if result["drift_detected"])
    target_report = build_target_drift(reference_df, incoming_df, config, target=target)
    return {
        "summary": {
            "features_checked": len(result_dicts),
            "drifted_features": detected_count,
            "high_drift_features": sum(1 for result in result_dicts if result["drift_level"] == "high"),
            "medium_drift_features": sum(
                1 for result in result_dicts if result["drift_level"] == "medium"
            ),
        },
        "features": result_dicts,
        "target": target_report,
        "explanations": explanations[:12],
    }


def population_stability_index(reference: pd.Series, incoming: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    inc = pd.to_numeric(incoming, errors="coerce").dropna()
    if ref.empty or inc.empty:
        return 0.0
    quantiles = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(quantiles) <= 2:
        values = sorted(set(ref.unique()).union(set(inc.unique())))
        ref_counts = ref.value_counts(normalize=True).reindex(values, fill_value=0).to_numpy()
        inc_counts = inc.value_counts(normalize=True).reindex(values, fill_value=0).to_numpy()
    else:
        quantiles[0] = -np.inf
        quantiles[-1] = np.inf
        ref_counts = pd.cut(ref, bins=quantiles, include_lowest=True).value_counts(normalize=True, sort=False)
        inc_counts = pd.cut(inc, bins=quantiles, include_lowest=True).value_counts(normalize=True, sort=False)
        ref_counts = ref_counts.to_numpy()
        inc_counts = inc_counts.to_numpy()
    epsilon = 1e-6
    ref_counts = np.clip(ref_counts, epsilon, None)
    inc_counts = np.clip(inc_counts, epsilon, None)
    return float(np.sum((inc_counts - ref_counts) * np.log(inc_counts / ref_counts)))


def categorical_js(reference: pd.Series, incoming: pd.Series) -> float:
    ref = reference.fillna("__missing__").astype(str)
    inc = incoming.fillna("__missing__").astype(str)
    values = sorted(set(ref.unique()).union(set(inc.unique())))
    ref_dist = ref.value_counts(normalize=True).reindex(values, fill_value=0).to_numpy()
    inc_dist = inc.value_counts(normalize=True).reindex(values, fill_value=0).to_numpy()
    return float(jensenshannon(ref_dist, inc_dist, base=2.0) ** 2)


def safe_ks(reference: pd.Series, incoming: pd.Series) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    inc = pd.to_numeric(incoming, errors="coerce").dropna()
    if ref.empty or inc.empty:
        return 0.0
    return float(ks_2samp(ref, inc).statistic)


def drift_level(
    *,
    psi: float | None,
    js: float | None,
    missing_delta: float,
    thresholds: dict[str, Any],
) -> str:
    abs_missing = abs(missing_delta)
    if (
        (psi is not None and psi >= float(thresholds["high_psi_threshold"]))
        or (js is not None and js >= float(thresholds["high_js_threshold"]))
        or abs_missing >= float(thresholds["high_missing_delta_threshold"])
    ):
        return "high"
    if (
        (psi is not None and psi >= float(thresholds["psi_threshold"]))
        or (js is not None and js >= float(thresholds["js_threshold"]))
        or abs_missing >= float(thresholds["missing_delta_threshold"])
    ):
        return "medium"
    if (
        (psi is not None and psi >= float(thresholds["psi_threshold"]) / 2)
        or (js is not None and js >= float(thresholds["js_threshold"]) / 2)
        or abs_missing >= float(thresholds["missing_delta_threshold"]) / 2
    ):
        return "low"
    return "none"


def build_target_drift(
    reference_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str,
) -> dict[str, Any]:
    if target not in reference_df.columns or target not in incoming_df.columns:
        return {"available": False}
    reference_prev = float(reference_df[target].mean())
    incoming_prev = float(incoming_df[target].mean())
    js = categorical_js(reference_df[target], incoming_df[target])
    detected = js >= float(config["drift"]["js_threshold"])
    return {
        "available": True,
        "reference_positive_rate": reference_prev,
        "incoming_positive_rate": incoming_prev,
        "positive_rate_delta": incoming_prev - reference_prev,
        "js_divergence": js,
        "drift_detected": detected,
    }


def explain_feature_drift(result: FeatureDriftResult) -> str:
    pieces = [f"{result.feature} shows {result.drift_level} drift"]
    if result.psi is not None:
        pieces.append(f"PSI {result.psi:.3f}")
    if result.ks_statistic is not None:
        pieces.append(f"KS {result.ks_statistic:.3f}")
    if result.js_divergence is not None:
        pieces.append(f"JS {result.js_divergence:.3f}")
    if abs(result.missing_rate_delta) >= 0.01:
        pieces.append(f"missing rate changed by {result.missing_rate_delta:+.1%}")
    return "; ".join(pieces) + "."


def _feature_sort_key(result: dict[str, Any]) -> float:
    severity = {"none": 0, "low": 1, "medium": 2, "high": 3}[result["drift_level"]]
    score = max(
        result.get("psi") or 0,
        result.get("ks_statistic") or 0,
        result.get("js_divergence") or 0,
        abs(result.get("missing_rate_delta") or 0),
    )
    return severity * 10 + score
