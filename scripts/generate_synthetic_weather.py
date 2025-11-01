#!/usr/bin/env python3
"""Generate a synthetic hourly weather dataset aligned with the power consumption timestamps."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"


def load_reference_index() -> pd.DatetimeIndex:
    train_path = PROCESSED_DIR / "train.parquet"
    valid_path = PROCESSED_DIR / "valid.parquet"
    test_path = PROCESSED_DIR / "test.parquet"

    if not train_path.exists() or not valid_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Missing processed parquet files. Run prepare_dataset.py before generating weather data."
        )

    frames = [
        pd.read_parquet(train_path),
        pd.read_parquet(valid_path),
        pd.read_parquet(test_path),
    ]
    combined_index = pd.concat(frames).index.sort_values().unique()
    return combined_index


def synthesize_weather(index: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    hours_since_start = (index - index[0]).total_seconds() / 3600.0

    # Daily temperature cycle with seasonal drift
    seasonal = 5 * np.sin(2 * np.pi * hours_since_start / (24 * 365))
    diurnal = 7 * np.sin(2 * np.pi * (index.hour - 6) / 24)
    temperature_c = 24 + seasonal + diurnal + rng.normal(0, 1.0, size=len(index))

    # Humidity inversely related to temperature with noise
    humidity_pct = np.clip(70 - (temperature_c - 24) * 2 + rng.normal(0, 4, len(index)), 30, 95)

    # Wind speed with low-frequency variations
    wind_speed_mps = np.clip(
        1.5 + 0.5 * np.sin(2 * np.pi * hours_since_start / 168) + rng.normal(0, 0.3, len(index)),
        0,
        None,
    )

    # Solar irradiance peaks at midday and is zero at night
    solar_base = np.maximum(0, np.sin(2 * np.pi * (index.hour) / 24))
    solar_irradiance_wm2 = solar_base * (rng.normal(500, 50, len(index))) * (humidity_pct / 100) ** -0.3
    solar_irradiance_wm2 = np.clip(solar_irradiance_wm2, 0, None)

    df = pd.DataFrame(
        {
            "timestamp": index,
            "temperature_c": temperature_c,
            "humidity_pct": humidity_pct,
            "wind_speed_mps": wind_speed_mps,
            "solar_irradiance_wm2": solar_irradiance_wm2,
        }
    )
    return df


def main() -> None:
    index = load_reference_index()
    weather_df = synthesize_weather(index)
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EXTERNAL_DIR / "weather_hourly.csv"
    weather_df.to_csv(out_path, index=False)
    print(f"Saved synthetic weather data to {out_path} ({len(weather_df)} rows).")


if __name__ == "__main__":
    main()
