#!/usr/bin/env python3
"""Train a Temporal Fusion Transformer model with weather covariates for load forecasting."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import mlflow
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

TARGET_COLUMN = "Global_active_power"
GROUP_COLUMN = "series_id"


def load_split(name: str, time_offset: int) -> tuple[pd.DataFrame, int]:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed split '{name}' not found at {path}")
    df = pd.read_parquet(path).reset_index().rename(columns={"index": "timestamp"})
    df["time_idx"] = np.arange(time_offset, time_offset + len(df))
    df[GROUP_COLUMN] = "household"
    return df, time_offset + len(df)


def build_datasets(
    encoder_length: int,
    prediction_length: int,
) -> tuple[TimeSeriesDataSet, TimeSeriesDataSet, TimeSeriesDataSet, list[str]]:
    next_offset = 0
    train_df, next_offset = load_split("train", next_offset)
    valid_df, next_offset = load_split("valid", next_offset)
    test_df, _ = load_split("test", next_offset)

    base_cols = ["timestamp", "time_idx", GROUP_COLUMN, TARGET_COLUMN]
    feature_cols = [c for c in train_df.columns if c not in base_cols]

    known_reals = feature_cols

    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target=TARGET_COLUMN,
        group_ids=[GROUP_COLUMN],
        max_encoder_length=encoder_length,
        max_prediction_length=prediction_length,
        time_varying_known_reals=known_reals,
        time_varying_unknown_reals=[TARGET_COLUMN],
        target_normalizer=GroupNormalizer(groups=[GROUP_COLUMN]),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    validation = TimeSeriesDataSet.from_dataset(training, valid_df, predict=False, stop_randomization=True)
    testing = TimeSeriesDataSet.from_dataset(training, test_df, predict=False, stop_randomization=True)
    return training, validation, testing, known_reals


def train_tft(
    encoder_length: int,
    prediction_length: int,
    max_epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict:
    seed_everything(42, workers=True)
    training, validation, testing, known_reals = build_datasets(encoder_length, prediction_length)

    train_loader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    test_loader = testing.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=learning_rate,
        hidden_size=64,
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=32,
        loss=QuantileLoss(),
        output_size=7,
        log_interval=50,
        log_val_interval=1,
    )

    logger = CSVLogger(save_dir=str(REPORTS_DIR / "logs"), name="tft")
    checkpoint_dir = MODEL_DIR / "tft"
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="tft-{epoch:02d}-{val_loss:.4f}",
        save_top_k=2,
        monitor="val_loss",
        mode="min",
    )
    early_stopping = EarlyStopping(monitor="val_loss", patience=5, mode="min")

    trainer = Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        log_every_n_steps=25,
        logger=logger,
        callbacks=[checkpoint_callback, early_stopping],
        gradient_clip_val=0.5,
    )

    trainer.fit(model, train_loader, val_loader)
    best_path = checkpoint_callback.best_model_path
    if best_path:
        model = TemporalFusionTransformer.load_from_checkpoint(best_path)

    quantiles = torch.tensor(model.loss.quantiles)
    median_idx = int(torch.argmin(torch.abs(quantiles - 0.5)))

    def evaluate(loader) -> dict[str, float]:
        preds: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        model.eval()
        with torch.no_grad():
            for x, y in loader:
                output = model(x)
                median_pred = output.prediction[..., median_idx]
                preds.append(median_pred.reshape(-1))
                targets.append(y[0].reshape(-1))
        pred_tensor = torch.cat(preds)
        target_tensor = torch.cat(targets)
        mae = torch.mean(torch.abs(target_tensor - pred_tensor)).item()
        rmse = torch.sqrt(torch.mean((target_tensor - pred_tensor) ** 2)).item()
        mape = (
            torch.mean(torch.abs((target_tensor - pred_tensor) / torch.clamp(target_tensor, min=1e-3))).item()
            * 100
        )
        return {"mae": mae, "rmse": rmse, "mape": mape}

    metrics = {
        "validation": evaluate(val_loader),
        "test": evaluate(test_loader),
        "checkpoint_path": best_path,
        "logger_path": logger.log_dir,
        "known_reals": known_reals,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TFT model with weather covariates.")
    parser.add_argument("--encoder-length", type=int, default=168, help="Encoder (look-back) length in hours.")
    parser.add_argument("--prediction-length", type=int, default=24, help="Forecast horizon in hours.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum epochs for training.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate.")
    args = parser.parse_args()

    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
    mlflow.set_experiment("energy-coach-tft")
    run_name = f"tft_e{args.encoder_length}_p{args.prediction_length}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "encoder_length": args.encoder_length,
                "prediction_length": args.prediction_length,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
            }
        )

        metrics = train_tft(
            encoder_length=args.encoder_length,
            prediction_length=args.prediction_length,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
        )

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        metrics_path = REPORTS_DIR / "tft_metrics.csv"
        df_metrics = pd.DataFrame(
            [
                {
                    "split": split,
                    "mae": values["mae"],
                    "rmse": values["rmse"],
                    "mape": values["mape"],
                }
                for split, values in metrics.items()
                if isinstance(values, dict)
            ]
        )
        if metrics_path.exists():
            existing = pd.read_csv(metrics_path)
            df_metrics = pd.concat([existing, df_metrics], ignore_index=True)
        df_metrics.to_csv(metrics_path, index=False)

        for split_name, values in metrics.items():
            if isinstance(values, dict):
                for metric_name, metric_value in values.items():
                    mlflow.log_metric(f"{split_name}_{metric_name}", metric_value)

        if metrics.get("checkpoint_path"):
            mlflow.log_artifact(metrics["checkpoint_path"], artifact_path="checkpoints")
        if metrics.get("logger_path"):
            mlflow.log_artifacts(metrics["logger_path"], artifact_path="logs")

        mlflow.log_text("\n".join(metrics.get("known_reals", [])), artifact_path="metadata", artifact_file="known_reals.txt")

        print("Metrics logged to", metrics_path)
        print("Best checkpoint:", metrics["checkpoint_path"])
        print("CSV logs in:", metrics["logger_path"])


if __name__ == "__main__":
    main()
