from __future__ import annotations

from pathlib import Path

from conftest import make_test_config, write_test_config

from shiftlab.data import make_synthetic_diabetes_like_data
from shiftlab.pipeline import run_pipeline


def test_full_pipeline_creates_required_artifacts(tmp_path, monkeypatch) -> None:
    config = make_test_config(tmp_path)
    config_path = write_test_config(tmp_path, config)
    synthetic = make_synthetic_diabetes_like_data(n_rows=800, random_seed=10)

    def fake_load_raw_dataset(_config):
        return synthetic, {
            "source": "test_synthetic",
            "path": str(tmp_path / "raw.csv"),
            "fallback_used": True,
            "source_url": _config["dataset"]["source_url"],
        }

    monkeypatch.setattr("shiftlab.pipeline.load_raw_dataset", fake_load_raw_dataset)
    result = run_pipeline(config_path)

    paths = result["paths"]
    required = [
        "prepared",
        "incoming_shifted",
        "original_model",
        "retrained_model",
        "baseline",
        "drift",
        "degradation",
        "retraining",
        "html",
    ]
    for key in required:
        assert Path(paths[key]).exists()

    assert "historical_test" in result["baseline"]
    assert "summary" in result["drift"]
    assert "degraded" in result["degradation"]
    assert "promotion_recommendation" in result["retraining"]
