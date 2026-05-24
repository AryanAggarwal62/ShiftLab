from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def make_test_config(tmp_path: Path) -> dict[str, Any]:
    return {
        "project": {"name": "ShiftLabTest", "random_seed": 7},
        "dataset": {
            "uci_id": 891,
            "target": "Diabetes_binary",
            "sample_size": 800,
            "allow_synthetic_fallback": True,
            "source_url": "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators",
            "data_url": "https://archive.ics.uci.edu/static/public/891/data.csv",
        },
        "artifacts": {
            "data_dir": str(tmp_path / "artifacts" / "data"),
            "models_dir": str(tmp_path / "artifacts" / "models"),
            "reports_dir": str(tmp_path / "artifacts" / "reports"),
        },
        "splits": {
            "historical_train_size": 0.60,
            "historical_test_size": 0.20,
            "incoming_pool_size": 0.20,
            "incoming_retrain_size": 0.50,
        },
        "model": {
            "threshold_beta": 2.0,
            "validation_size": 0.20,
            "max_iter": 500,
            "class_weight": "balanced",
        },
        "shift": {
            "name": "older_higher_risk_population",
            "description": "Test shift scenario.",
            "positive_multiplier": 2.2,
            "older_age_min": 10,
            "high_bmi_min": 30,
            "high_gen_health_min": 4,
            "age_multiplier": 1.8,
            "bmi_multiplier": 1.5,
            "high_bp_multiplier": 1.4,
            "poor_health_multiplier": 1.5,
            "measurement_suppression_rate": 0.25,
            "feature_mutation_rates": {"HighBP": 0.12, "HighChol": 0.10, "GenHlth": 0.10, "BMI": 0.10},
            "missingness_rates": {"BMI": 0.10, "GenHlth": 0.08, "PhysHlth": 0.12},
        },
        "drift": {
            "psi_threshold": 0.20,
            "js_threshold": 0.10,
            "missing_delta_threshold": 0.05,
            "high_psi_threshold": 0.25,
            "high_js_threshold": 0.20,
            "high_missing_delta_threshold": 0.15,
        },
        "degradation": {
            "auroc_drop": 0.05,
            "recall_drop": 0.10,
            "f1_drop": 0.08,
            "false_negative_increase_pct": 0.20,
        },
        "retraining": {
            "min_recall_improvement": 0.03,
            "min_f2_improvement": 0.03,
            "max_auroc_regression": 0.01,
            "max_historical_f1_regression": 0.05,
        },
    }


def write_test_config(tmp_path: Path, config: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
