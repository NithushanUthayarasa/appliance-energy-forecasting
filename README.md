# Appliance Energy Prediction Using Deep Learning

> **Status:** Setup / Development Stage (Stage 1 complete — EDA, preprocessing, feature engineering, and modeling have not yet started. No experimental results are reported yet.)

## Project Overview

This repository contains an end-to-end, reproducible machine learning and deep learning project for an **AI Intern Technical Assessment**. The project focuses on multivariate time-series forecasting of household appliance energy consumption using historical consumption, indoor/outdoor environmental sensor data, and time-related features.

## Objective

Build, evaluate, and document a leakage-free forecasting pipeline that compares statistical/classical baselines against deep learning sequence models (LSTM and GRU), following professional ML engineering practices rather than a single monolithic notebook.

## Dataset

- **Raw dataset location:** `data/raw/energy_data_set.csv` (kept out of version control by default; see `.gitignore`)
- **Target variable:** `Appliances` (energy consumption)
- **Sampling interval:** Approximately 10-minute intervals *(to be verified during Stage 2 EDA)*

## Problem Definition

Given multivariate observations available up to time `t`, predict appliance energy consumption at the next time step (`t + 10 minutes`).

## Planned Methodology

The project is executed sequentially, stage by stage, with evidence-based decisions at each step:

1. Data validation, chronological sorting, and Exploratory Data Analysis (EDA)
2. Chronological train / validation / test split (70% / 15% / 15%) — no random splitting or shuffling
3. Leakage-safe preprocessing (missing value handling, outlier investigation)
4. Feature engineering (time/cyclical features, lag features, shifted rolling statistics, domain interactions)
5. Evidence-based feature selection (correlation, importance, ablation)
6. Scaling fitted strictly on training data and temporal sequence generation
7. Baseline models (Naive persistence, Linear Regression, Random Forest)
8. Deep learning models (LSTM, GRU) and controlled hyperparameter optimization
9. Final evaluation on the untouched test set and detailed error analysis
10. Comprehensive report and interview-ready documentation

## Project Structure

```text
ApplianceEnergy-DeepLearning/
├── data/
│   ├── raw/
│   │   └── energy_data_set.csv
│   └── processed/
├── notebooks/
├── src/
├── experiments/
├── models/
├── figures/
│   ├── eda/
│   ├── features/
│   ├── training/
│   └── evaluation/
├── reports/
├── .venv/                  # Local virtual environment (ignored by Git)
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Environment Setup

This project uses Python 3.12 with a dedicated virtual environment located at `.venv`.

### Windows (PowerShell)

```powershell
# Create virtual environment (if recreating from scratch)
py -3.12 -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

## Installation

With the virtual environment activated:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Jupyter Kernel

A dedicated Jupyter kernel is registered for this environment:

- **Kernel name:** `appliance-energy-ml`
- **Display name:** `Python (Appliance Energy ML)`

To register it manually:

```powershell
python -m ipykernel install --user --name appliance-energy-ml --display-name "Python (Appliance Energy ML)"
```

## Reproducibility

- Exact dependency versions are pinned in `requirements.txt`.
- Random seeds will be fixed (`SEED = 42`) across Python, NumPy, and TensorFlow during modeling stages.
- Preprocessing transformations, imputers, and scalers will be fitted strictly on the training split to prevent data leakage.
- The test set remains untouched until final evaluation of the locked pipeline.

## Planned Models

- **Naive Baseline:** `y(t) = y(t - 1)`
- **Linear Regression** (tabular engineered features)
- **Random Forest Regressor** (tabular engineered features)
- **LSTM** (sequence model)
- **GRU** (sequence model)

## Evaluation Metrics

All models will be evaluated in the original target units using:

- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R²** (Coefficient of Determination)
- **MAPE** (Mean Absolute Percentage Error, where appropriate)

*No performance metrics are reported yet.*

## Future Work

- Complete Stage 2 EDA and data quality audit
- Implement modular pipeline modules under `src/` and analysis notebooks under `notebooks/`
- Run baseline and deep learning experiments with tracked results under `experiments/`
- Compile final technical report and transparent AI usage declaration under `reports/`
