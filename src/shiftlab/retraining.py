"""Retraining comparison and recommendation logic."""

from __future__ import annotations

from typing import Any

import pandas as pd

from shiftlab.metrics import metric_report_to_dict
from shiftlab.modeling import evaluate_bundle, train_model_bundle
from shiftlab.schema import TARGET_COLUMN, Recommendation, dataclass_to_dict


def train_retrained_bundle(
    historical_train: pd.DataFrame,
    incoming_retrain: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str = TARGET_COLUMN,
) -> dict[str, Any]:
    updated_training = pd.concat([historical_train, incoming_retrain], ignore_index=True)
    return train_model_bundle(updated_training, config, target=target, model_name="retrained")


def compare_retrained_model(
    original_bundle: dict[str, Any],
    retrained_bundle: dict[str, Any],
    historical_test: pd.DataFrame,
    incoming_test: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str = TARGET_COLUMN,
) -> dict[str, Any]:
    original_incoming = evaluate_bundle(original_bundle, incoming_test, target=target)
    retrained_incoming = evaluate_bundle(retrained_bundle, incoming_test, target=target)
    original_historical = evaluate_bundle(original_bundle, historical_test, target=target)
    retrained_historical = evaluate_bundle(retrained_bundle, historical_test, target=target)

    original_incoming_dict = metric_report_to_dict(original_incoming)
    retrained_incoming_dict = metric_report_to_dict(retrained_incoming)
    original_historical_dict = metric_report_to_dict(original_historical)
    retrained_historical_dict = metric_report_to_dict(retrained_historical)

    incoming_improvements = {
        "auroc": retrained_incoming_dict["auroc"] - original_incoming_dict["auroc"],
        "recall": retrained_incoming_dict["recall"] - original_incoming_dict["recall"],
        "f1": retrained_incoming_dict["f1"] - original_incoming_dict["f1"],
        "fbeta_2": retrained_incoming_dict["fbeta_2"] - original_incoming_dict["fbeta_2"],
        "average_precision": retrained_incoming_dict["average_precision"]
        - original_incoming_dict["average_precision"],
    }
    historical_regressions = {
        "auroc": original_historical_dict["auroc"] - retrained_historical_dict["auroc"],
        "recall": original_historical_dict["recall"] - retrained_historical_dict["recall"],
        "f1": original_historical_dict["f1"] - retrained_historical_dict["f1"],
        "fbeta_2": original_historical_dict["fbeta_2"] - retrained_historical_dict["fbeta_2"],
    }
    recommendation = recommend_model_action(
        incoming_improvements=incoming_improvements,
        historical_regressions=historical_regressions,
        config=config,
    )
    return {
        "original_on_incoming": original_incoming_dict,
        "retrained_on_incoming": retrained_incoming_dict,
        "original_on_historical": original_historical_dict,
        "retrained_on_historical": retrained_historical_dict,
        "incoming_improvements": incoming_improvements,
        "historical_regressions": historical_regressions,
        "promotion_recommendation": recommendation,
    }


def recommend_model_action(
    *,
    incoming_improvements: dict[str, float],
    historical_regressions: dict[str, float],
    config: dict[str, Any],
) -> dict[str, Any]:
    thresholds = config["retraining"]
    recall_improved = incoming_improvements["recall"] >= float(thresholds["min_recall_improvement"])
    f2_improved = incoming_improvements["fbeta_2"] >= float(thresholds["min_f2_improvement"])
    auroc_ok = incoming_improvements["auroc"] >= -float(thresholds["max_auroc_regression"])
    historical_ok = historical_regressions["f1"] <= float(thresholds["max_historical_f1_regression"])

    if (recall_improved or f2_improved) and auroc_ok and historical_ok:
        action = "promote_retrained"
        reasons = [
            "Retraining improved shifted-population recall or F2.",
            "Shifted AUROC did not regress beyond tolerance.",
            "Historical F1 stayed within the allowed regression tolerance.",
        ]
    elif recall_improved or f2_improved:
        action = "retrain_candidate"
        reasons = [
            "Retraining helped at least one recall-oriented shifted metric.",
            "Promotion needs review because another guardrail regressed.",
        ]
    else:
        action = "monitor"
        reasons = [
            "Retraining did not meaningfully improve recall-oriented shifted metrics.",
            "Continue monitoring or investigate other responses before promotion.",
        ]
    return {"action": action, "reasons": reasons}


def build_final_recommendation(
    drift_report: dict[str, Any],
    degradation_report: dict[str, Any],
    retraining_comparison: dict[str, Any],
) -> dict[str, Any]:
    drifted = drift_report["summary"]["drifted_features"] > 0 or drift_report["target"].get(
        "drift_detected", False
    )
    degraded = degradation_report["degraded"]
    retraining_action = retraining_comparison["promotion_recommendation"]["action"]

    reasons: list[str] = []
    if drifted:
        reasons.append(
            f"Drift was detected in {drift_report['summary']['drifted_features']} input features."
        )
    else:
        reasons.append("No material input drift was detected.")
    if degraded:
        reasons.extend(degradation_report["reasons"])
    else:
        reasons.append("The original model did not cross configured degradation thresholds.")
    reasons.extend(retraining_comparison["promotion_recommendation"]["reasons"])

    if retraining_action == "promote_retrained" and drifted and degraded:
        action = "promote_retrained"
    elif degraded and drifted:
        action = "retrain_candidate"
    elif drifted:
        action = "monitor"
    else:
        action = "keep_original"

    recommendation = Recommendation(
        action=action,
        reasons=reasons,
        metric_drops=degradation_report["metric_drops"],
        drift_summary=drift_report["summary"],
    )
    return dataclass_to_dict(recommendation)
