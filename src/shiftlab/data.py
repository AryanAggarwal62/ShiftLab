"""Dataset loading, messy-data simulation, cleaning, and persistence."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from shiftlab.schema import BINARY_FEATURES, RANGE_CONSTRAINTS, TARGET_COLUMN, validate_dataset

CDC_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]


def ensure_artifact_dirs(config: dict[str, Any]) -> None:
    for key in ("data_dir", "models_dir", "reports_dir"):
        Path(config["artifacts"][key]).mkdir(parents=True, exist_ok=True)


def load_raw_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the CDC diabetes dataset from cache, UCI, or deterministic fallback."""
    data_dir = Path(config["artifacts"]["data_dir"])
    raw_path = data_dir / "raw_diabetes.csv"
    metadata_path = data_dir / "raw_diabetes_source.json"
    dataset_config = config["dataset"]
    seed = int(config["project"]["random_seed"])
    sample_size = dataset_config.get("sample_size")

    if raw_path.exists():
        df = pd.read_csv(raw_path)
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["source"] = f"local_cache:{metadata.get('source', 'unknown')}"
        else:
            metadata = {"source": "local_cache:unknown", "fallback_used": False}
        metadata["path"] = str(raw_path)
        return _sample_if_needed(df, sample_size, seed), metadata

    try:
        from ucimlrepo import fetch_ucirepo

        fetched = fetch_ucirepo(id=int(dataset_config["uci_id"]))
        features = fetched.data.features.copy()
        targets = fetched.data.targets.copy()
        if isinstance(targets, pd.DataFrame):
            target = targets.iloc[:, 0]
        else:
            target = pd.Series(targets, name=TARGET_COLUMN)
        df = pd.concat([target.rename(TARGET_COLUMN), features], axis=1)
        df.to_csv(raw_path, index=False)
        metadata = {
            "source": "uci",
            "path": str(raw_path),
            "fallback_used": False,
            "source_url": dataset_config.get("source_url"),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return _sample_if_needed(df, sample_size, seed), metadata
    except Exception as exc:  # noqa: BLE001 - fallback is intentional for local SSL issues.
        direct_df, direct_metadata = _load_direct_uci_csv(dataset_config, raw_path, metadata_path, exc)
        if direct_df is not None:
            return _sample_if_needed(direct_df, sample_size, seed), direct_metadata
        if not dataset_config.get("allow_synthetic_fallback", False):
            raise RuntimeError("Unable to fetch UCI dataset and fallback is disabled.") from exc
        df = make_synthetic_diabetes_like_data(
            n_rows=int(sample_size or 30000),
            random_seed=seed,
        )
        df.to_csv(raw_path, index=False)
        metadata = {
            "source": "synthetic_fallback",
            "path": str(raw_path),
            "fallback_used": True,
            "fetch_error": str(exc),
            "source_url": dataset_config.get("source_url"),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return df, metadata


def _load_direct_uci_csv(
    dataset_config: dict[str, Any],
    raw_path: Path,
    metadata_path: Path,
    original_error: Exception,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Load UCI's public CSV directly when the ucimlrepo client cannot connect."""
    data_url = dataset_config.get("data_url")
    if not data_url:
        return None, {}
    try:
        import requests
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        response = requests.get(data_url, timeout=60, verify=False)
        response.raise_for_status()
        df = pd.read_csv(StringIO(response.text))
        df.to_csv(raw_path, index=False)
        metadata = {
            "source": "uci_direct_csv",
            "path": str(raw_path),
            "fallback_used": False,
            "source_url": dataset_config.get("source_url"),
            "data_url": data_url,
            "client_fetch_error": str(original_error),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return df, metadata
    except Exception:
        return None, {}


def make_synthetic_diabetes_like_data(n_rows: int = 30000, random_seed: int = 42) -> pd.DataFrame:
    """Create an offline BRFSS-like dataset with the same public feature shape.

    The fallback is only for reproducible local demos when network access is not
    available. The README and reports still cite the intended public UCI dataset.
    """
    rng = np.random.default_rng(random_seed)
    age = rng.choice(np.arange(1, 14), size=n_rows, p=_normalize(np.arange(1, 14) ** 1.2))
    sex = rng.binomial(1, 0.48, size=n_rows)
    bmi = np.clip(rng.normal(25 + age * 0.55 + sex * 0.8, 5.5, size=n_rows), 12, 65).round()
    high_bp_prob = _sigmoid(-3.0 + 0.20 * age + 0.055 * (bmi - 25))
    high_chol_prob = _sigmoid(-2.5 + 0.16 * age + 0.035 * (bmi - 25))
    high_bp = rng.binomial(1, high_bp_prob)
    high_chol = rng.binomial(1, high_chol_prob)
    gen_hlth_score = np.clip(
        np.round(1 + 0.09 * age + 0.04 * (bmi - 25) + high_bp + rng.normal(0, 0.9, n_rows)),
        1,
        5,
    )
    phys_hlth = np.clip(
        rng.poisson(np.maximum(1, gen_hlth_score * 1.8 + high_bp * 2.2)), 0, 30
    )
    ment_hlth = np.clip(rng.poisson(3 + (gen_hlth_score >= 4) * 2.5), 0, 30)
    smoker = rng.binomial(1, _sigmoid(-1.0 + 0.07 * age))
    stroke = rng.binomial(1, _sigmoid(-5.0 + 0.20 * age + 0.6 * high_bp))
    heart = rng.binomial(1, _sigmoid(-4.4 + 0.18 * age + 0.6 * high_bp + 0.5 * high_chol))
    phys_activity = rng.binomial(1, _sigmoid(1.1 - 0.08 * age - 0.35 * (gen_hlth_score >= 4)))
    fruits = rng.binomial(1, 0.62, size=n_rows)
    veggies = rng.binomial(1, 0.79, size=n_rows)
    heavy_alcohol = rng.binomial(1, 0.055, size=n_rows)
    healthcare = rng.binomial(1, 0.94, size=n_rows)
    no_doc_cost = rng.binomial(1, 0.08 + 0.05 * (1 - healthcare), size=n_rows)
    diff_walk = rng.binomial(1, _sigmoid(-3.0 + 0.12 * age + 0.5 * (gen_hlth_score >= 4)))
    education = rng.choice(np.arange(1, 7), size=n_rows, p=[0.02, 0.05, 0.12, 0.28, 0.30, 0.23])
    income = rng.choice(np.arange(1, 9), size=n_rows, p=[0.05, 0.07, 0.09, 0.12, 0.14, 0.17, 0.18, 0.18])

    diabetes_prob = _sigmoid(
        -6.0
        + 0.24 * age
        + 0.075 * (bmi - 25)
        + 0.85 * high_bp
        + 0.45 * high_chol
        + 0.35 * (gen_hlth_score >= 4)
        + 0.25 * heart
        - 0.20 * phys_activity
    )
    diabetes = rng.binomial(1, diabetes_prob)

    return pd.DataFrame(
        {
            TARGET_COLUMN: diabetes,
            "HighBP": high_bp,
            "HighChol": high_chol,
            "CholCheck": rng.binomial(1, 0.96, size=n_rows),
            "BMI": bmi.astype(int),
            "Smoker": smoker,
            "Stroke": stroke,
            "HeartDiseaseorAttack": heart,
            "PhysActivity": phys_activity,
            "Fruits": fruits,
            "Veggies": veggies,
            "HvyAlcoholConsump": heavy_alcohol,
            "AnyHealthcare": healthcare,
            "NoDocbcCost": no_doc_cost,
            "GenHlth": gen_hlth_score.astype(int),
            "MentHlth": ment_hlth.astype(int),
            "PhysHlth": phys_hlth.astype(int),
            "DiffWalk": diff_walk,
            "Sex": sex,
            "Age": age,
            "Education": education,
            "Income": income,
        }
    )


def create_messy_copy(df: pd.DataFrame, random_seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inject deterministic data quality issues to make cleaning visible."""
    rng = np.random.default_rng(random_seed)
    messy = df.copy()
    notes: dict[str, Any] = {
        "missingness_injected": {},
        "unusual_values_injected": {},
        "duplicates_injected": 0,
    }

    missing_rates = {"BMI": 0.025, "GenHlth": 0.015, "PhysHlth": 0.035, "Income": 0.02}
    for column, rate in missing_rates.items():
        if column not in messy.columns:
            continue
        mask = rng.random(len(messy)) < rate
        messy.loc[mask, column] = np.nan
        notes["missingness_injected"][column] = int(mask.sum())

    unusual_rules = {
        "BMI": [-1, 99],
        "MentHlth": [45],
        "PhysHlth": [45],
        "Age": [0, 15],
    }
    for column, values in unusual_rules.items():
        if column not in messy.columns:
            continue
        count = max(1, int(len(messy) * 0.002))
        indexes = rng.choice(messy.index, size=count, replace=False)
        messy.loc[indexes, column] = rng.choice(values, size=count)
        notes["unusual_values_injected"][column] = int(count)

    duplicate_count = min(100, max(1, int(len(messy) * 0.002)))
    duplicates = messy.sample(n=duplicate_count, random_state=random_seed)
    messy = pd.concat([messy, duplicates], ignore_index=True)
    notes["duplicates_injected"] = int(duplicate_count)
    return messy, notes


def clean_dataset(df: pd.DataFrame, target: str = TARGET_COLUMN) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean invalid values while preserving missingness for model imputation."""
    cleaned = df.copy()
    report: dict[str, Any] = {
        "rows_before": int(len(cleaned)),
        "rows_after": 0,
        "duplicates_removed": 0,
        "invalid_values_set_missing": {},
        "non_strict_validation_notes": validate_dataset(cleaned, target=target, strict=False),
    }

    duplicate_mask = cleaned.duplicated()
    report["duplicates_removed"] = int(duplicate_mask.sum())
    cleaned = cleaned.loc[~duplicate_mask].copy()

    if target in cleaned.columns:
        cleaned[target] = pd.to_numeric(cleaned[target], errors="coerce")
        cleaned = cleaned[cleaned[target].isin([0, 1])].copy()
        cleaned[target] = cleaned[target].astype(int)

    for column in BINARY_FEATURES.intersection(cleaned.columns):
        values = pd.to_numeric(cleaned[column], errors="coerce")
        invalid = values.notna() & ~values.isin([0, 1])
        if invalid.any():
            report["invalid_values_set_missing"][column] = int(invalid.sum())
        cleaned[column] = values.mask(invalid)

    for column, (minimum, maximum) in RANGE_CONSTRAINTS.items():
        if column not in cleaned.columns or column == target:
            continue
        values = pd.to_numeric(cleaned[column], errors="coerce")
        invalid = values.notna() & ((values < minimum) | (values > maximum))
        if invalid.any():
            report["invalid_values_set_missing"][column] = int(invalid.sum())
        cleaned[column] = values.mask(invalid)

    report["rows_after"] = int(len(cleaned))
    report["missing_rates_after_cleaning"] = (
        cleaned.drop(columns=[target], errors="ignore").isna().mean().round(4).to_dict()
    )
    validate_dataset(cleaned, target=target, strict=True)
    return cleaned.reset_index(drop=True), report


def save_table(df: pd.DataFrame, path: Path) -> None:
    """Save a dataframe, preferring parquet with a pickle fallback for lean envs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:
        df.to_pickle(path)


def load_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.read_pickle(path)


def _sample_if_needed(df: pd.DataFrame, sample_size: int | None, seed: int) -> pd.DataFrame:
    if not sample_size or len(df) <= int(sample_size):
        return df.reset_index(drop=True)
    sampled, _ = train_test_split(
        df,
        train_size=int(sample_size),
        stratify=df[TARGET_COLUMN] if TARGET_COLUMN in df.columns else None,
        random_state=seed,
    )
    return sampled.reset_index(drop=True)


def _normalize(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    return values / values.sum()


def _sigmoid(values: np.ndarray | float) -> np.ndarray | float:
    return 1 / (1 + np.exp(-values))
