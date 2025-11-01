#!/usr/bin/env python3
"""Preprocess the household power consumption dataset for forecasting experiments."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "household_power_consumption.txt"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass
class PreprocessConfig:
    freq: str = "1H"
    train_cutoff: str = "2009-11-01"
    valid_cutoff: str = "2010-11-01"
    weather_csv: str | None = None


def load_raw_dataset() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_DATA_PATH}")

    df = pd.read_csv(
        RAW_DATA_PATH,
        sep=";",
        na_values="?",
        low_memory=False,
    )
    df["timestamp"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
    )
    df = df.drop(columns=["Date", "Time"]).dropna(subset=["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    return df


def load_weather_dataset(weather_path: Path, freq: str) -> pd.DataFrame:
    weather = pd.read_csv(weather_path)
    if "timestamp" not in weather.columns:
        raise ValueError("Weather dataset must include a 'timestamp' column.")
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    weather = weather.set_index("timestamp").sort_index()
    numeric_cols = weather.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        raise ValueError("Weather dataset must contain at least one numeric column.")
    weather = weather[numeric_cols]
    weather = weather.resample(freq.lower()).mean().interpolate(limit_direction="both")
    weather = weather.add_prefix("weather_")
    return weather


def engineer_features(
    df: pd.DataFrame, cfg: PreprocessConfig, weather_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    hourly = df.resample(cfg.freq.lower()).mean().ffill()
    hourly["hour"] = hourly.index.hour
    hourly["day_of_week"] = hourly.index.dayofweek
    hourly["month"] = hourly.index.month
    hourly["is_weekend"] = (hourly["day_of_week"] >= 5).astype(int)

    # Lag features for auto-regressive baselines
    for lag in (1, 2, 3, 6, 12, 24):
        hourly[f"lag_{lag}"] = hourly["Global_active_power"].shift(lag)

    # Rolling statistics for trend context
    for window in (6, 12, 24, 72):
        hourly[f"rolling_mean_{window}"] = (
            hourly["Global_active_power"].rolling(window).mean()
        )
        hourly[f"rolling_std_{window}"] = (
            hourly["Global_active_power"].rolling(window).std()
        )

    if weather_df is not None:
        hourly = hourly.join(weather_df, how="left")

    enriched = hourly.dropna()
    return enriched


def split_datasets(df: pd.DataFrame, cfg: PreprocessConfig) -> dict[str, pd.DataFrame]:
    train = df.loc[: cfg.train_cutoff]
    valid = df.loc[cfg.train_cutoff : cfg.valid_cutoff]
    test = df.loc[cfg.valid_cutoff :]
    return {"train": train, "valid": valid, "test": test}


def persist_frames(frames: dict[str, pd.DataFrame]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, frame in frames.items():
        out_path = PROCESSED_DIR / f"{split_name}.parquet"
        frame.to_parquet(out_path, engine="pyarrow", index=True)

    summary = (
        pd.DataFrame(
            {
                split: {
                    "rows": df.shape[0],
                    "start": df.index.min(),
                    "end": df.index.max(),
                }
                for split, df in frames.items()
            }
        )
        .T.reset_index()
        .rename(columns={"index": "split"})
    )
    summary.to_csv(INTERIM_DIR / "dataset_summary.csv", index=False)


def main(cfg: PreprocessConfig) -> None:
    df = load_raw_dataset()
    weather_df = None
    if cfg.weather_csv:
        weather_path = Path(cfg.weather_csv)
        if not weather_path.exists():
            raise FileNotFoundError(f"Weather CSV not found at {weather_path}")
        weather_df = load_weather_dataset(weather_path, cfg.freq)
    enriched = engineer_features(df, cfg, weather_df=weather_df)
    splits = split_datasets(enriched, cfg)
    persist_frames(splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare dataset for energy forecasting.")
    parser.add_argument("--freq", default="1H", help="Resampling frequency.")
    parser.add_argument("--train-cutoff", default="2009-11-01", help="Train/valid split date.")
    parser.add_argument("--valid-cutoff", default="2010-11-01", help="Valid/test split date.")
    parser.add_argument("--weather-csv", help="Optional path to hourly weather CSV to join.")
    args = parser.parse_args()

    config = PreprocessConfig(
        freq=args.freq,
        train_cutoff=args.train_cutoff,
        valid_cutoff=args.valid_cutoff,
        weather_csv=args.weather_csv,
    )
    main(config)
