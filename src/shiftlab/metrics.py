"""Model evaluation and degradation checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from shiftlab.schema import MetricReport, dataclass_to_dict, json_safe


def select_threshold(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    *,
    beta: float = 2.0,
) -> float:
    """Choose the threshold that maximizes F-beta on validation data."""
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        y_pred = (y_proba >= threshold).astype(int)
        score = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def compute_metric_report(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    *,
    threshold: float,
) -> MetricReport:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return MetricReport(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        fbeta_2=float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        auroc=_safe_metric(roc_auc_score, y_true, y_proba),
        average_precision=_safe_metric(average_precision_score, y_true, y_proba),
        brier_score=_safe_metric(brier_score_loss, y_true, y_proba),
        confusion_matrix={
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        threshold=float(threshold),
    )


def metric_report_to_dict(report: MetricReport) -> dict[str, Any]:
    return dataclass_to_dict(report)


def compare_metric_reports(
    reference: MetricReport,
    incoming: MetricReport,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compare original historical metrics to incoming shifted metrics."""
    ref = metric_report_to_dict(reference)
    inc = metric_report_to_dict(incoming)
    drops = {
        "auroc": _drop(ref["auroc"], inc["auroc"]),
        "recall": _drop(ref["recall"], inc["recall"]),
        "f1": _drop(ref["f1"], inc["f1"]),
        "fbeta_2": _drop(ref["fbeta_2"], inc["fbeta_2"]),
        "average_precision": _drop(ref["average_precision"], inc["average_precision"]),
    }
    ref_fn = ref["confusion_matrix"]["false_negative"]
    inc_fn = inc["confusion_matrix"]["false_negative"]
    false_negative_increase_pct = (inc_fn - ref_fn) / max(ref_fn, 1)
    thresholds = config["degradation"]
    flags = {
        "auroc_drop": drops["auroc"] >= float(thresholds["auroc_drop"]),
        "recall_drop": drops["recall"] >= float(thresholds["recall_drop"]),
        "f1_drop": drops["f1"] >= float(thresholds["f1_drop"]),
        "false_negative_increase": false_negative_increase_pct
        >= float(thresholds["false_negative_increase_pct"]),
    }
    degraded = any(flags.values())
    reasons = []
    if flags["auroc_drop"]:
        reasons.append(f"AUROC dropped by {drops['auroc']:.3f}.")
    if flags["recall_drop"]:
        reasons.append(f"Recall dropped by {drops['recall']:.3f}.")
    if flags["f1_drop"]:
        reasons.append(f"F1 dropped by {drops['f1']:.3f}.")
    if flags["false_negative_increase"]:
        reasons.append(f"False negatives increased by {false_negative_increase_pct:.1%}.")
    if not reasons:
        reasons.append("No configured degradation threshold was crossed.")

    return json_safe(
        {
            "historical_test": ref,
            "incoming_test": inc,
            "metric_drops": drops,
            "false_negative_increase_pct": float(false_negative_increase_pct),
            "flags": flags,
            "degraded": degraded,
            "reasons": reasons,
        }
    )


def _safe_metric(metric_fn: Any, y_true: pd.Series | np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(metric_fn(y_true, y_score))
    except ValueError:
        return float("nan")


def _drop(reference: float | None, incoming: float | None) -> float:
    if reference is None or incoming is None:
        return 0.0
    return float(reference - incoming)
