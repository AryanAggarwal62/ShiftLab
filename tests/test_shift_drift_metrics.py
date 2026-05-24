from __future__ import annotations

import pandas as pd
from conftest import make_test_config

from shiftlab.data import make_synthetic_diabetes_like_data
from shiftlab.drift import build_drift_report
from shiftlab.metrics import compare_metric_reports, compute_metric_report
from shiftlab.schema import MetricReport
from shiftlab.shift import build_default_scenario, simulate_shift


def test_shift_simulation_changes_distribution_and_preserves_columns(tmp_path) -> None:
    config = make_test_config(tmp_path)
    df = make_synthetic_diabetes_like_data(n_rows=1000, random_seed=4)
    scenario = build_default_scenario(config)
    shifted, summary = simulate_shift(df, scenario)

    assert list(shifted.columns) == list(df.columns)
    assert shifted["Diabetes_binary"].mean() > df["Diabetes_binary"].mean()
    assert summary["scenario"]["name"] == "older_higher_risk_population"
    assert shifted[["BMI", "GenHlth", "PhysHlth"]].isna().sum().sum() > 0


def test_drift_detection_flags_known_numeric_and_missingness_shift(tmp_path) -> None:
    config = make_test_config(tmp_path)
    reference = make_synthetic_diabetes_like_data(n_rows=800, random_seed=5)
    incoming = reference.copy()
    incoming["BMI"] = incoming["BMI"] + 12
    incoming.loc[:150, "PhysHlth"] = pd.NA

    report = build_drift_report(reference, incoming, config)
    drifted = {row["feature"]: row for row in report["features"] if row["drift_detected"]}

    assert "BMI" in drifted
    assert "PhysHlth" in drifted


def test_metric_report_computes_expected_confusion_matrix() -> None:
    report = compute_metric_report(
        [0, 0, 1, 1],
        pd.Series([0.1, 0.8, 0.7, 0.9]).to_numpy(),
        threshold=0.5,
    )

    assert report.confusion_matrix == {
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 0,
        "true_positive": 2,
    }
    assert report.recall == 1.0


def test_degradation_flags_trigger_on_metric_drop(tmp_path) -> None:
    config = make_test_config(tmp_path)
    historical = MetricReport(
        accuracy=0.8,
        precision=0.7,
        recall=0.8,
        f1=0.75,
        fbeta_2=0.78,
        auroc=0.86,
        average_precision=0.80,
        brier_score=0.12,
        confusion_matrix={"true_negative": 80, "false_positive": 20, "false_negative": 10, "true_positive": 40},
        threshold=0.5,
    )
    incoming = MetricReport(
        accuracy=0.7,
        precision=0.6,
        recall=0.62,
        f1=0.61,
        fbeta_2=0.62,
        auroc=0.76,
        average_precision=0.65,
        brier_score=0.18,
        confusion_matrix={"true_negative": 70, "false_positive": 30, "false_negative": 20, "true_positive": 32},
        threshold=0.5,
    )

    report = compare_metric_reports(historical, incoming, config)

    assert report["degraded"] is True
    assert report["flags"]["auroc_drop"] is True
    assert report["flags"]["recall_drop"] is True
