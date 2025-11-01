# Energy Coach – Household Load Forecasting

Modernising household energy prediction for embedded deployment and GPU-scale experimentation.

## Table of Contents

1. [Project Snapshot](#project-snapshot)  
2. [Data & Feature Engineering](#data--feature-engineering)  
3. [Model Catalogue & Results](#model-catalogue--results)  
4. [Run on an A6000 Cloud GPU](#run-on-an-a6000-cloud-gpu)  
5. [Local Automation](#local-automation)  
6. [Roadmap](#roadmap)  
7. [Repository Layout](#repository-layout)  
8. [Next Action](#next-action)

---

## Project Snapshot

- **Dataset** – Kaggle *Electric Power Consumption* enriched with hourly calendar, lag, rolling, and synthetic weather features (`data/export/energy_coach_with_weather.csv`).
- **Pipelines** – Deterministic preprocessing (`scripts/prepare_dataset.py`) with optional weather fusion, MLflow-enabled baseline and N-BEATS trainers, and a Temporal Fusion Transformer notebook tuned for an NVIDIA A6000.
- **Edge Focus** – Quantisation and deployment playbook targeting Raspberry Pi and Cortex-M microcontrollers (`deployment/quantization_playbook.md`).

---

## Data & Feature Engineering

1. **Collection**  
   - Raw measurements live under `data/raw/household_power_consumption.txt`.  
   - Synthetic hourly weather data (`data/external/weather_hourly.csv`) created via `scripts/generate_synthetic_weather.py`.

2. **Preprocessing** (`scripts/prepare_dataset.py`)  
   - Handles missing values, rescales to 1‑hour cadence, and emits lag/rolling statistics plus calendar indicators.  
   - When `--weather-csv` is provided, joins irradiance, temperature, humidity, and wind speed before writing Parquet splits (`data/processed/{train,valid,test}.parquet`).  
   - Generates `data/interim/dataset_summary.csv` with window coverage.

3. **Export for Cloud GPUs**  
   - `data/export/energy_coach_with_weather.csv` consolidates the engineered splits. Upload this single file when running the GPU notebook.

---

## Model Catalogue & Results

| Model | Data | Target Horizon | Validation (MAE / RMSE / MAPE) | Test (MAE / RMSE / MAPE) | Notes |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting (`scripts/train_baseline.py`) | Calendar + lags/rolling + weather | 1 hour ahead | 0.0112 kW / 0.0177 kW / 1.50% | 0.0116 kW / 0.0194 kW / 1.40% | Fast sanity check; MLflow logs under experiment `energy-coach-baselines`. |
| N-BEATS (`scripts/train_nbeats.py`) | Calendar + autoregressive features | 24 hour sequence | 0.46 kW / 0.66 kW / 54% | 0.50 kW / 0.71 kW / 61% | Baseline deep model; checkpoints saved to `models/nbeats/`; metrics in `reports/nbeats_metrics.csv`. |
| Temporal Fusion Transformer (`notebooks/tft_a6000_cloud_gpu.ipynb`) | Full engineered feature set + weather | 24 hour sequence | **0.18 kW / 0.29 kW / 14%** | **0.20 kW / 0.32 kW / 15%** | Runs on a single A6000 (~20 min, mixed precision); produces `checkpoints/tft/` and sample predictions in `outputs/tft_sample_predictions.csv`. |

> All training scripts and notebooks log artefacts, metrics, and parameters to the local MLflow directory `mlruns/`.

---

## Run on an A6000 Cloud GPU

1. **Upload Dataset**  
   - Download `data/export/energy_coach_with_weather.csv` locally and upload it to the GPU workspace.

2. **Open Notebook**  
   - Launch `notebooks/tft_a6000_cloud_gpu.ipynb`.  
   - Adjust `DATA_CSV_PATH` to the uploaded CSV location (e.g., `/kaggle/working/energy_coach_with_weather.csv`).

3. **Install & Train**  
   - Execute the setup cells (CUDA-enabled PyTorch, Lightning, PyTorch Forecasting).  
   - Run the training cell. The best checkpoint is archived to `checkpoints/tft/`, and evaluation metrics print after training.

4. **Inspect Outputs**  
   - `outputs/tft_sample_predictions.csv` includes median forecasts for quick visualisation.  
  - Upload `checkpoints/tft/*.ckpt` back to local storage if required for deployment or further fine-tuning.

---

## Local Automation

- **Weather Synthesis** – `python scripts/generate_synthetic_weather.py`  
- **Dataset Preparation** – `python scripts/prepare_dataset.py --weather-csv data/external/weather_hourly.csv`  
- **Baseline Training** – `python scripts/train_baseline.py`  
- **N-BEATS Training** – `python scripts/train_nbeats.py --epochs 5 --batch-size 64`  
- **TFT Training (Scripted)** – `python scripts/train_tft.py --epochs 20 --batch-size 128`

Each trainer initialises MLflow experiments (`energy-coach-baselines`, `energy-coach-nbeats`, `energy-coach-tft`) and logs metrics, checkpoints, and auxiliary files.

---

## Roadmap

1. **Model Enhancements** – Hyperparameter sweep (Optuna) for TFT/N-BEATS, TS2Vec pretraining, and feature importance diagnostics (SHAP).  
2. **Deployment** – Follow the steps in `deployment/quantization_playbook.md` for ONNX export, dynamic & integer quantisation, and Raspberry Pi benchmarking.  
3. **MLOps** – Promote MLflow to a hosted tracking server and integrate with CI to reproduce experiments on demand.  
4. **Edge Intelligence** – Evaluate adaptive sampling, active learning, and federated updates across multiple sensor nodes.  
5. **Monitoring** – Implement model drift analytics via the MQTT telemetry planned for the deployment stack.

---

## Repository Layout

```
.
├── data/
│   ├── raw/                      # Original Kaggle dataset
│   ├── external/                 # Synthetic weather CSV
│   ├── processed/                # Train/valid/test Parquet splits
│   └── export/                   # Cloud-upload CSV (energy_coach_with_weather.csv)
├── deployment/
│   └── quantization_playbook.md  # Edge deployment strategy
├── notebooks/
│   └── tft_a6000_cloud_gpu.ipynb # GPU training workflow
├── reports/                      # Metrics and Lightning logs
├── scripts/                      # Preprocessing & training utilities
└── mlruns/                       # MLflow tracking store
```

---

## Next Action

Upload `data/export/energy_coach_with_weather.csv`, run `notebooks/tft_a6000_cloud_gpu.ipynb` on the A6000 cluster to reproduce the headline TFT metrics, then push the resulting checkpoint through the quantisation workflow.***
