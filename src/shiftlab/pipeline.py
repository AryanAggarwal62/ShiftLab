"""Command-line pipeline for the complete ShiftLab workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from shiftlab.data import (
    clean_dataset,
    create_messy_copy,
    ensure_artifact_dirs,
    load_raw_dataset,
    save_table,
)
from shiftlab.drift import build_drift_report
from shiftlab.metrics import compare_metric_reports, metric_report_to_dict
from shiftlab.modeling import evaluate_bundle, save_model_bundle, train_model_bundle
from shiftlab.reporting import read_json, render_html_report, write_json
from shiftlab.retraining import (
    build_final_recommendation,
    compare_retrained_model,
    train_retrained_bundle,
)
from shiftlab.schema import TARGET_COLUMN, dataclass_to_dict, json_safe
from shiftlab.shift import build_default_scenario, simulate_shift
from shiftlab.splits import make_historical_splits, split_incoming_data


def load_config(config_path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def artifact_paths(config: dict[str, Any]) -> dict[str, Path]:
    data_dir = Path(config["artifacts"]["data_dir"])
    models_dir = Path(config["artifacts"]["models_dir"])
    reports_dir = Path(config["artifacts"]["reports_dir"])
    return {
        "raw": data_dir / "raw_diabetes.csv",
        "messy": data_dir / "messy_diabetes.csv",
        "prepared": data_dir / "prepared_diabetes.parquet",
        "incoming_shifted": data_dir / "incoming_shifted.parquet",
        "original_model": models_dir / "original_model.joblib",
        "retrained_model": models_dir / "retrained_model.joblib",
        "data_quality": reports_dir / "data_quality.json",
        "baseline": reports_dir / "baseline_metrics.json",
        "drift": reports_dir / "drift_report.json",
        "degradation": reports_dir / "degradation_report.json",
        "retraining": reports_dir / "retraining_comparison.json",
        "recommendation": reports_dir / "recommendation.json",
        "html": reports_dir / "shiftlab_report.html",
    }


def run_pipeline(
    config_path: str | Path = "configs/default.yaml",
    *,
    sample_size: int | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    if sample_size is not None:
        config["dataset"]["sample_size"] = sample_size
    ensure_artifact_dirs(config)
    paths = artifact_paths(config)
    target = config["dataset"].get("target", TARGET_COLUMN)
    seed = int(config["project"]["random_seed"])

    raw_df, source_info = load_raw_dataset(config)
    messy_df, messy_report = create_messy_copy(raw_df, random_seed=seed)
    messy_df.to_csv(paths["messy"], index=False)
    prepared_df, cleaning_report = clean_dataset(messy_df, target=target)
    save_table(prepared_df, paths["prepared"])

    splits = make_historical_splits(prepared_df, config, target=target)
    original_bundle = train_model_bundle(
        splits["historical_train"],
        config,
        target=target,
        model_name="original",
    )
    baseline_metrics = evaluate_bundle(original_bundle, splits["historical_test"], target=target)
    save_model_bundle(original_bundle, str(paths["original_model"]))

    scenario = build_default_scenario(config)
    incoming_shifted, shift_summary = simulate_shift(
        splits["incoming_pool"],
        scenario,
        target=target,
    )
    save_table(incoming_shifted, paths["incoming_shifted"])
    incoming_splits = split_incoming_data(incoming_shifted, config, target=target)

    drift_report = build_drift_report(
        splits["historical_train"],
        incoming_splits["incoming_test"],
        config,
        target=target,
    )
    incoming_original_metrics = evaluate_bundle(
        original_bundle,
        incoming_splits["incoming_test"],
        target=target,
    )
    degradation_report = compare_metric_reports(
        baseline_metrics,
        incoming_original_metrics,
        config,
    )

    retrained_bundle = train_retrained_bundle(
        splits["historical_train"],
        incoming_splits["incoming_retrain"],
        config,
        target=target,
    )
    save_model_bundle(retrained_bundle, str(paths["retrained_model"]))
    retraining_report = compare_retrained_model(
        original_bundle,
        retrained_bundle,
        splits["historical_test"],
        incoming_splits["incoming_test"],
        config,
        target=target,
    )
    recommendation = build_final_recommendation(
        drift_report,
        degradation_report,
        retraining_report,
    )

    data_quality_report = {
        "dataset": source_info,
        "messy_copy": messy_report,
        "cleaning": cleaning_report,
        "splits": {
            "historical_train": len(splits["historical_train"]),
            "historical_test": len(splits["historical_test"]),
            "incoming_pool": len(splits["incoming_pool"]),
            "incoming_retrain": len(incoming_splits["incoming_retrain"]),
            "incoming_test": len(incoming_splits["incoming_test"]),
        },
        "class_balance": {
            "prepared_positive_rate": float(prepared_df[target].mean()),
            "historical_train_positive_rate": float(splits["historical_train"][target].mean()),
            "historical_test_positive_rate": float(splits["historical_test"][target].mean()),
            "incoming_test_positive_rate": float(incoming_splits["incoming_test"][target].mean()),
        },
    }

    baseline_payload = {
        "historical_test": metric_report_to_dict(baseline_metrics),
        "validation": dataclass_to_dict(original_bundle["validation_metrics"]),
        "model": {
            "type": original_bundle["model_type"],
            "threshold": original_bundle["threshold"],
            "trained_at": original_bundle["trained_at"],
            "features": original_bundle["feature_columns"],
        },
    }
    shift_payload = {
        "scenario": dataclass_to_dict(scenario),
        **shift_summary,
    }
    drift_report["shift"] = shift_payload

    write_json(paths["data_quality"], data_quality_report)
    write_json(paths["baseline"], baseline_payload)
    write_json(paths["drift"], drift_report)
    write_json(paths["degradation"], degradation_report)
    write_json(paths["retraining"], retraining_report)
    write_json(paths["recommendation"], recommendation)

    report_context = {
        "dataset": {
            **source_info,
            "source_note": _source_note(source_info),
        },
        "data_quality": data_quality_report,
        "baseline": metric_report_to_dict(baseline_metrics),
        "shift": shift_payload,
        "drift": drift_report,
        "degradation": degradation_report,
        "retraining": retraining_report,
        "recommendation": recommendation,
    }
    render_html_report(paths["html"], report_context)

    return json_safe(
        {
            "paths": {key: str(value) for key, value in paths.items()},
            "baseline": baseline_payload,
            "drift": drift_report,
            "degradation": degradation_report,
            "retraining": retraining_report,
            "recommendation": recommendation,
        }
    )


def generate_report_only(config_path: str | Path = "configs/default.yaml") -> Path:
    config = load_config(config_path)
    paths = artifact_paths(config)
    data_quality = read_json(paths["data_quality"])
    baseline = read_json(paths["baseline"])
    drift = read_json(paths["drift"])
    degradation = read_json(paths["degradation"])
    retraining = read_json(paths["retraining"])
    recommendation = read_json(paths["recommendation"])
    context = {
        "dataset": {
            **data_quality["dataset"],
            "source_note": _source_note(data_quality["dataset"]),
        },
        "data_quality": data_quality,
        "baseline": baseline["historical_test"],
        "shift": drift.get(
            "shift",
            {
                "scenario": {"description": "Shift scenario metadata was not found."},
                "summary_text": [],
            },
        ),
        "drift": drift,
        "degradation": degradation,
        "retraining": retraining,
        "recommendation": recommendation,
    }
    render_html_report(paths["html"], context)
    return paths["html"]


def _source_note(source_info: dict[str, Any]) -> str:
    if source_info.get("fallback_used"):
        return (
            "Offline synthetic fallback data was used because the UCI dataset could not be "
            "downloaded in this environment. The fallback preserves the CDC diabetes risk "
            "feature shape for a reproducible local demo."
        )
    return (
        "Data source: UCI Machine Learning Repository, CDC Diabetes Health Indicators "
        "dataset, a tabular health and survey classification dataset."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the ShiftLab ML monitoring workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the full workflow.")
    run_parser.add_argument("--config", default="configs/default.yaml")
    run_parser.add_argument("--sample-size", type=int, default=None)

    report_parser = subparsers.add_parser("report", help="Regenerate the HTML report from JSON artifacts.")
    report_parser.add_argument("--config", default="configs/default.yaml")

    args = parser.parse_args(argv)
    if args.command == "run":
        result = run_pipeline(args.config, sample_size=args.sample_size)
        print(f"ShiftLab complete. HTML report: {result['paths']['html']}")
    elif args.command == "report":
        path = generate_report_only(args.config)
        print(f"Report regenerated: {path}")


if __name__ == "__main__":
    main()
