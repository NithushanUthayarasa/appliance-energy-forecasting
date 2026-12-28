# Appliance Energy Prediction Using Deep Learning

A reproducible multivariate time-series forecasting pipeline for predicting household appliance energy consumption using classical machine-learning baselines and deep-learning sequence models.

**Status:** Model Development and Optimization

---

## Project Overview

This project implements a leakage-aware, modular forecasting pipeline that combines:

- historical appliance energy consumption
- indoor temperature and relative humidity measurements across multiple rooms
- outdoor environmental and weather-related variables
- derived temporal and cyclical features
- lagged target values and shifted rolling statistics
- classical regression baselines compared against LSTM and GRU recurrent neural networks

All modeling, scaling, feature selection, and sequence construction steps preserve chronological ordering to ensure realistic out-of-sample evaluation.

## Dataset

- **Location:** `data/raw/energy_data_set.csv` (kept out of version control via `.gitignore` and treated as read-only)
- **Observations:** `19,735` rows × `29` original columns
- **Sampling interval:** Exact `10 minutes` (contiguous, gap-free timeline from `2016-01-11 17:00:00` to `2016-05-27 18:00:00`)
- **Timestamp column:** `date`
- **Target variable:** `Appliances` (Wh)
- **Data quality:** `0` missing values, `0` duplicate rows, `0` duplicate timestamps

## Problem Definition

This is a chronological multivariate time-series forecasting problem formulated as one-step-ahead prediction:

> Given observations available up to time `t`, predict appliance energy consumption at `t + 10 minutes`.

## Pipeline

```text
Raw Data
   ↓
EDA & Data Quality Analysis
   ↓
Chronological Preprocessing
   ↓
Feature Engineering
   ↓
Feature Selection / Ablation
   ↓
Training-Only Scaling
   ↓
Temporal Sequence Generation
   ↓
Classical Baselines
   ↓
LSTM
   ↓
GRU
   ↓
GRU Hyperparameter Optimization (Next)
   ↓
Final Locked Test Evaluation (Pending)
```

## Data Splitting

The dataset is split strictly in chronological order with no random splitting or shuffling:

- **70% Training** — model fitting, feature-selection rankings, and scaler fitting
- **15% Validation** — feature ablation, sequence-length comparison, model selection, and optimization
- **15% Test** — reserved and completely untouched until final locked evaluation

Sequence-model training uses `shuffle=False` to preserve temporal order.

## Feature Engineering

Derived features are constructed without using future observations and include:

- cyclical time encodings (`hour_sin`, `hour_cos`, `day_of_week_sin`, `day_of_week_cos`) and weekend indicator (`is_weekend`)
- strictly historical appliance lag features (`1` to `1008` steps)
- shifted historical rolling mean and standard deviation features (`6` and `18` steps via `shift(1).rolling(...)`)
- indoor/outdoor temperature × relative-humidity interactions
- indoor-minus-outdoor temperature difference domain features

Not every generated candidate feature was retained. Training-only correlation ranking, Random Forest feature importance, and controlled validation ablation narrowed `72` candidate features down to a final selected set of **`35` features** (excluding exact duplicate random noise variables `rv1`/`rv2` and redundant raw calendar counters).

## Preprocessing and Leakage Prevention

- Strict chronological train/validation/test splitting with no shuffling
- Independent within-split target construction (`shift(-1)`), dropping the final row of each split so targets never cross split boundaries
- Training-only `StandardScaler` fitting for both input features (`final_feature_scaler.joblib`) and target values (`final_target_scaler.joblib`)
- Original Wh target values preserved separately so all reported metrics are inverse-transformed back into physical units
- Conservative within-split temporal sequence construction ensuring exact 10-minute spacing and zero cross-split leakage
- Validation-only model comparison; the test set remains isolated and unused
- Raw dataset treated as strictly read-only with SHA-256 verification

## Models

### Linear Regression
Classical linear baseline fitted on the standardized `35`-feature tabular representation.

### Random Forest
Tree-based baseline (`RandomForestRegressor`, `n_estimators=300`, `random_state=42`) fitted on the standardized `35`-feature tabular representation.

### LSTM
Single-layer recurrent sequence baseline (`LSTM(64) → Dropout(0.20) → Dense(32, relu) → Dense(1)`) evaluated across sequence lengths `36`, `72`, `144`, and `288` (`L = 1008` omitted due to CPU compute cost and 34% validation-sample loss).

### GRU
Single-layer gated recurrent baseline matching LSTM capacity (`GRU(64) → Dropout(0.20) → Dense(32, relu) → Dense(1)`) evaluated under identical controls across sequence lengths `36`, `72`, `144`, and `288`.

Current leading GRU configuration prior to controlled optimization:

- **Sequence length:** `144` (24 hours)
- **GRU units:** `64`
- **Dropout:** `0.20`
- **Dense units:** `32` (`relu`)
- **Learning rate:** `0.001` (`Adam`)
- **Batch size:** `64`

## Current Validation Results

All metrics below are **validation results** in original physical units (**Wh**) — final locked test evaluation has not yet been performed.

| Model | MAE (Wh) | RMSE (Wh) | R² | MAPE |
| :--- | ---: | ---: | ---: | ---: |
| Linear Regression | 26.6897 | 59.9009 | 0.5784 | 25.8207% |
| Random Forest (`n=300`, untuned) | 42.4029 | 79.2188 | 0.2626 | 44.5944% |
| LSTM (`L=72`, best RMSE) | 29.4597 | 62.1248 | 0.5304 | 29.4449% |
| GRU (`L=144`) | 27.5305 | 58.0475 | 0.5800 | 28.4792% |

The current `GRU (L=144)` configuration provides the best validation `RMSE` and `R²` among the evaluated models, while `Linear Regression` retains lower validation `MAE` and `MAPE`. Controlled hyperparameter optimization is the next step before final model selection.

## Evaluation

Models are evaluated in original **Wh** units using:

- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error — primary model-selection metric)
- **R²** (Coefficient of Determination)
- **MAPE** (Mean Absolute Percentage Error — secondary metric, interpreted cautiously because low baseline consumption values amplify relative percentage errors)

Visual diagnostics saved under `figures/` include training/validation loss curves, actual vs. predicted time-series windows, residual plots, feature importances, and model comparison charts.

## Optimization Status

- `GRU (L=144)` is the current leading candidate from baseline recurrent comparison.
- Controlled GRU hyperparameter optimization is pending (next step).
- Optimization will use training and validation data only, with validation `RMSE` as the primary selection criterion.
- The test set remains locked and untouched.
- Final model selection and test evaluation will occur only after optimization is complete.

## Project Structure

```text
ApplianceEnergy-DeepLearning/
├── data/
│   ├── raw/
│   │   └── energy_data_set.csv
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_sequence_preparation.ipynb
│   ├── 05_baseline_models.ipynb
│   ├── 06_lstm.ipynb
│   └── 07_gru.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_preprocessing.py
│   ├── sequence_builder.py
│   ├── baseline_models.py
│   └── deep_learning_models.py
├── experiments/
│   ├── feature_ablation_results.csv
│   ├── baseline_results.csv
│   ├── random_forest_feature_importance.csv
│   ├── lstm_results.csv
│   └── gru_results.csv
├── models/
├── figures/
│   ├── eda/
│   ├── features/
│   ├── modeling/
│   ├── training/
│   └── evaluation/
├── reports/
│   ├── exploratory_data_analysis.md
│   ├── data_preprocessing.md
│   ├── feature_engineering.md
│   ├── modeling_preprocessing.md
│   ├── baseline_models.md
│   ├── lstm_model.md
│   └── gru_model.md
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Installation

Create and activate a virtual environment, then install the pinned dependencies:

```bash
python -m venv .venv
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

To register the dedicated Jupyter kernel:

```bash
python -m ipykernel install --user --name appliance-energy-ml --display-name "Python (Appliance Energy ML)"
```

## Reproducibility

- **Python:** `3.12`
- **Virtual environment:** `.venv` with pinned packages in `requirements.txt`
- **Random seed:** `42` across Python, NumPy, scikit-learn, and TensorFlow
- Deterministic chronological splitting, training-only scaler fitting, and leakage verification checks across modules and notebooks

## Documentation

- **`reports/`** — detailed methodology, data quality findings, feature engineering rationale, and model evaluation summaries
- **`notebooks/`** — clean, sequentially numbered reproducible analysis and modeling notebooks
- **`experiments/`** — tracked CSV records of ablation, baseline, LSTM, and GRU validation results

## Remaining Work

1. Complete controlled GRU hyperparameter optimization
2. Finalize the best model configuration using validation results
3. Evaluate the locked model on the untouched test set
4. Perform final error analysis across consumption ranges and temporal patterns
5. Complete final project documentation
