#!/usr/bin/env python3
"""Train a tree-based baseline model for short-term energy demand forecasting."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"


def load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed split '{name}' not found at {path}")
    return pd.read_parquet(path)


def train_model(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> tuple[GradientBoostingRegressor, dict]:
    feature_cols = [c for c in train_df.columns if c != "Global_active_power"]
    target_col = "Global_active_power"

    x_train, y_train = train_df[feature_cols], train_df[target_col]
    x_valid, y_valid = valid_df[feature_cols], valid_df[target_col]

    model = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
    )
    model.fit(x_train, y_train)

    preds = model.predict(x_valid)
    mse_valid = mean_squared_error(y_valid, preds)
    metrics = {
        "mae": mean_absolute_error(y_valid, preds),
        "rmse": float(np.sqrt(mse_valid)),
        "mape": np.mean(np.abs((y_valid - preds) / y_valid)) * 100,
    }
    return model, metrics


def evaluate_test(model: GradientBoostingRegressor, test_df: pd.DataFrame) -> dict:
    feature_cols = [c for c in test_df.columns if c != "Global_active_power"]
    target_col = "Global_active_power"

    preds = model.predict(test_df[feature_cols])
    mse_test = mean_squared_error(test_df[target_col], preds)
    metrics = {
        "mae": mean_absolute_error(test_df[target_col], preds),
        "rmse": float(np.sqrt(mse_test)),
        "mape": np.mean(
            np.abs(
                (test_df[target_col] - preds) / np.maximum(test_df[target_col], 1e-6)
            )
        )
        * 100,
    }
    return metrics


def persist_artifacts(model: GradientBoostingRegressor, metrics: dict, split: str) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"gbr_{split}.joblib"
    joblib.dump(model, model_path)

    report_path = REPORTS_DIR / "baseline_metrics.csv"
    metrics_df = pd.DataFrame(
        [{"split": split_name, **values} for split_name, values in metrics.items()]
    )
    if report_path.exists():
        existing = pd.read_csv(report_path)
        metrics_df = pd.concat([existing, metrics_df], ignore_index=True)
    metrics_df.to_csv(report_path, index=False)


def main() -> None:
    train_df = load_split("train")
    valid_df = load_split("valid")
    test_df = load_split("test")

    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
    mlflow.set_experiment("energy-coach-baselines")

    with mlflow.start_run(run_name="gbr_hourly_forecast") as run:
        mlflow.log_param("model_type", "GradientBoostingRegressor")
        mlflow.log_params(
            {
                "n_estimators": 500,
                "learning_rate": 0.05,
                "max_depth": 5,
                "loss": "squared_error",
            }
        )
        mlflow.log_param("feature_count", len(train_df.columns) - 1)
        mlflow.log_param("train_rows", len(train_df))
        mlflow.log_param("valid_rows", len(valid_df))
        mlflow.log_param("test_rows", len(test_df))

        model, valid_metrics = train_model(train_df, valid_df)
        test_metrics = evaluate_test(model, test_df)

        for split_name, values in {"valid": valid_metrics, "test": test_metrics}.items():
            for metric_name, metric_value in values.items():
                mlflow.log_metric(f"{split_name}_{metric_name}", metric_value)

        persist_artifacts(model, {"valid": valid_metrics, "test": test_metrics}, "baseline")
        model_artifact_path = MODEL_DIR / "gbr_baseline.joblib"
        if model_artifact_path.exists():
            mlflow.log_artifact(model_artifact_path, artifact_path="models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline model for energy forecasting.")
    _ = parser.parse_args()
    main()
