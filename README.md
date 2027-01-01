# Appliance Energy Consumption Forecasting

## Multivariate Time-Series Deep Learning

A reproducible, leakage-controlled machine-learning engineering repository for one-step-ahead forecasting of residential appliance energy consumption using classical regression baselines and deep-learning sequence architectures (LSTM, GRU, and CNN-LSTM).

### Final Results at a Glance

| Model | Test MAE (Wh) | Test RMSE (Wh) | Test R² | Test MAPE |
| :--- | ---: | ---: | ---: | ---: |
| **Optimized GRU L=144** | `28.4500` | **`60.1121`** | **`0.5668`** | `26.3503%` |
| Linear Regression | **`26.8697`** | `60.5276` | `0.5608` | **`23.9350%`** |

```text
Selected model: Optimized GRU L=144
Selection criterion: Validation RMSE
Validation RMSE: 57.5064 Wh
Final test RMSE: 60.1121 Wh
Final test sequences: 2,817
Model parameters: 7,713
Reload prediction difference: 0.0 Wh
```

---

## 1. Project Overview

This repository implements an end-to-end multivariate time-series forecasting workflow built around strict chronological validation, training-only preprocessing, controlled experimentation, and a single locked test-set evaluation.

The project compares tabular baselines (**Linear Regression**, **Random Forest**) against recurrent and hybrid neural architectures (**LSTM**, **GRU**, **CNN-LSTM**, and a **controlled staged GRU optimization**) to evaluate whether temporal sequence modeling improves 10-minute-ahead appliance energy prediction on held-out future data.

This is an ML engineering and research forecasting project, not a production deployment.

---

## 2. Problem Definition

| Attribute | Specification |
| :--- | :--- |
| **Task** | Supervised multivariate time-series regression |
| **Forecasting target** | `Appliances` (Wh) |
| **Forecast horizon** | One step ahead (`t + 10 minutes`) |
| **Input formulation** | Historical and contemporaneous observations available up to time `t` |
| **Primary selection metric** | Validation RMSE (Wh) |
| **Supporting metrics** | MAE (Wh), R², and contextual MAPE (%) |

> Given information available up to timestamp `t`, predict household appliance energy consumption at timestamp `t + 10 minutes`.

MAPE is reported strictly for contextual reference because low baseline appliance readings amplify relative percentage errors.

---

## 3. Dataset

- **Dataset:** Appliance Energy Prediction Dataset
- **Local raw file:** `data/raw/energy_data_set.csv` (read-only, excluded from version control via `.gitignore`)
- **Observations:** `19,735` rows × `29` variables (`28` numeric signals + `date` timestamp)
- **Sampling interval:** Exact `10 minutes` (contiguous timeline, `0` gaps)
- **Date range:** `2016-01-11 17:00:00` to `2016-05-27 18:00:00` (`137 days 01:00:00`; 2016 is a leap year, giving `19,734` ten-minute intervals between the first and last timestamps.)
- **Data quality:** `0` missing values, `0` duplicate rows, `0` duplicate timestamps
- **Target (`Appliances`, Wh):** Mean `97.69`, Median `60.00`, Std `102.52`, Min `10.00`, Max `1,080.00`, Skewness `3.386`, Kurtosis `13.668`
- **Noise finding:** `rv1` and `rv2` are identical random variables (`max |rv1 - rv2| = 0.0`) and are excluded during feature selection.
- **Integrity checksum (SHA-256):** `2820BF712AD0275CB18B85A05250926100D8E65EBB9F4D2D016CA91EA152A25D` (`11,979,363` bytes)

---

## 4. End-to-End ML Workflow

```text
                 ┌─────────────────────────────────┐
                 │          Raw Dataset             │
                 │ Appliance Energy Prediction     │
                 │ 19,735 observations × 29 vars   │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │       Data Inspection & EDA     │
                 │ • Data quality & distributions  │
                 │ • Correlations & collinearity   │
                 │ • Autocorrelation & time trends │
                 │ • IQR-based outlier analysis    │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │         Preprocessing           │
                 │ • Chronological 70/15/15 split │
                 │ • Within-split target shifting │
                 │ • Leakage prevention            │
                 │ • Training-only scaling        │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │      Feature Engineering        │
                 │ • Historical lag features       │
                 │ • Shifted rolling statistics    │
                 │ • Cyclical time features        │
                 │ • Domain interaction features   │
                 │ • Feature selection: 72 → 35    │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │      Sequence Construction      │
                 │ • L = 36, 72, 144, 288, 1008   │
                 │ • Within-split temporal windows │
                 └────────────────┬────────────────┘
                                  │
                 ┌────────────────┴────────────────┐
                 │                                 │
                 ▼                                 ▼
       ┌──────────────────────┐        ┌─────────────────────────┐
       │   Baseline Models    │        │  Deep Learning Models   │
       │                      │        │                         │
       │ • Linear Regression  │        │ • LSTM                  │
       │ • Random Forest      │        │ • GRU                   │
       │                      │        │ • CNN-LSTM              │
       └──────────┬───────────┘        └────────────┬────────────┘
                  │                                 │
                  └────────────────┬────────────────┘
                                   ▼
                 ┌─────────────────────────────────┐
                 │    Validation-Based Evaluation  │
                 │ • MAE                           │
                 │ • RMSE                          │
                 │ • R²                            │
                 │ • MAPE                          │
                 │ • Residual analysis             │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │       GRU Optimization          │
                 │ • 6 controlled trials           │
                 │ • Capacity                      │
                 │ • Dropout                       │
                 │ • Learning rate                 │
                 │ • Validation RMSE selection     │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │          Final Model            │
                 │                                 │
                 │ Optimized GRU L = 144           │
                 │ GRU units = 32                  │
                 │ Dropout = 0.20                  │
                 │ Learning rate = 0.001           │
                 │ Parameters = 7,713              │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │      Locked Test Evaluation     │
                 │                                 │
                 │ Frozen model + frozen scalers   │
                 │ Test sequences = 2,817          │
                 │ No tuning / retraining          │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │        Final Test Results       │
                 │                                 │
                 │ MAE  = 28.4500 Wh               │
                 │ RMSE = 60.1121 Wh               │
                 │ R²   = 0.5668                  │
                 │ MAPE = 26.3503%                 │
                 └─────────────────────────────────┘
```

### Pipeline Stages and Engineering Objectives

| Stage | Primary Notebook / Module | Engineering Objective |
| :--- | :--- | :--- |
| Data quality & EDA | `01_eda.ipynb` | Verify schema, cadence, missingness, target skew, autocorrelation, and collinearity without transforming raw data. |
| Chronological partitioning | `02_preprocessing.ipynb`, `src/preprocessing.py` | Split time series into non-overlapping future blocks and prevent cross-boundary target leakage. |
| Feature engineering & selection | `03_feature_engineering.ipynb`, `src/feature_engineering.py` | Construct historical-only predictors (`72`), eliminate noise/redundancy, and retain `35` validated features. |
| Training-only scaling & sequences | `04_sequence_preparation.ipynb`, `src/model_preprocessing.py`, `src/sequence_builder.py` | Fit scalers strictly on eligible training rows (`12,805`) and build contiguous within-split tensors. |
| Classical baselines | `05_baseline_models.ipynb`, `src/baseline_models.py` | Establish strong tabular benchmarks (**Linear Regression**, **Random Forest**) before neural modeling. |
| Deep-learning architectures | `06_lstm.ipynb`, `07_gru.ipynb`, `09_cnn_lstm.ipynb`, `src/deep_learning_models.py` | Evaluate LSTM, GRU, and hybrid CNN-LSTM under identical chronological protocols and callbacks. |
| Controlled GRU optimization | `08_gru_optimization.ipynb` | Perform a small staged search over capacity, dropout, and learning rate around GRU `L=144`. |
| Model selection & freeze | `10_final_model_selection.ipynb` | Rank candidates strictly on validation RMSE and freeze the chosen model and scalers. |
| Final locked test evaluation | `11_final_test_evaluation.ipynb` | Audit the single evaluation on the untouched test split and verify artifact reproducibility. |

---

## 5. Data Preprocessing

Preprocessing preserves the raw CSV as read-only and applies strict chronological splitting with no shuffling or random sampling.

| Split | Share | Rows Before Target Shift | Rows After `shift(-1)` | Timestamp Range (Post-Shift) |
| :--- | ---: | ---: | ---: | :--- |
| **Train** | 70% | `13,814` | `13,813` | `2016-01-11 17:00:00` → `2016-04-16 15:00:00` |
| **Validation** | 15% | `2,960` | `2,959` | `2016-04-16 15:20:00` → `2016-05-07 04:20:00` |
| **Test** | 15% | `2,961` | `2,960` | `2016-05-07 04:40:00` → `2016-05-27 17:50:00` |

- Target variable `target_Appliances_t_plus_10m` is computed with `shift(-1)` **independently within each split**, dropping one boundary row per split so future targets never leak across splits.
- All observations (including high appliance spikes) are retained to avoid artificially flattening realistic demand variance.
- After constructing `Appliances_lag_1008` (7-day lookback), the initial `1,008` training rows lack full history and are dropped, yielding **`12,805` eligible training rows** for final scaler fitting and modeling.
- Separate `StandardScaler` instances are fitted on eligible training features (`final_feature_scaler.joblib`) and training targets (`final_target_scaler.joblib`) only. Metrics are always computed in original physical **Wh** units after inverse transformation.

---

## 6. Feature Engineering

Candidate feature expansion produced **`72` features**, which were reduced to **`35` finalized features** using training-only correlation ranking, Random Forest importance, and validation-set ablation:

- **Historical lag features:** Past appliance readings (including short-, daily-, and weekly-scale lags up to `1,008` steps)
- **Rolling statistics:** Shifted rolling mean and standard deviation windows (`6` and `18` steps) computed strictly from past observations
- **Temporal / cyclical features:** Sine/cosine encodings of hour-of-day and day-of-week plus weekend indicator (`is_weekend`)
- **Environmental features:** Selected indoor/outdoor temperature, humidity, pressure, wind speed, and visibility measurements
- **Domain interaction features:** Temperature–humidity interactions (`T3_x_RH3`, `T7_x_RH7`, `T9_x_RH9`) and indoor–outdoor thermal differential (`T6_minus_T_out`)

Exact duplicate random noise columns (`rv1`, `rv2`) and redundant raw calendar counters were excluded.

---

## 7. Feature Ablation

Validation performance (Linear Regression, original Wh units) across incremental feature groups from `experiments/feature_ablation_results.csv`:

| Feature Group | Features | Validation MAE (Wh) | Validation RMSE (Wh) | Validation R² |
| :--- | ---: | ---: | ---: | ---: |
| `A_base` | `28` | `28.5881` | `61.8700` | `0.5502` |
| `B_base_plus_time` | `40` | `29.5702` | `61.9389` | `0.5492` |
| `C_base_time_lag` | `49` | `28.7338` | `60.3876` | `0.5715` |
| `D_base_time_lag_rolling` | `53` | `28.6129` | `60.0753` | `0.5759` |
| `E_all_candidate_features` | `72` | `28.1871` | `60.0002` | `0.5770` |
| **`F_selected_final`** | **`35`** | **`26.6897`** | **`59.9009`** | **`0.5784`** |

The finalized `35`-feature subset outperformed the full `72`-feature candidate pool across all three validation metrics while reducing dimensionality by more than half.

---

## 8. Sequence Construction

Temporal windows are generated independently within each split using a conservative boundary reset so no sequence spans a train/validation or validation/test seam. Every timestep inside a window is separated by exactly 10 minutes.

| Context Length (`L`) | Approx. History | Train Tensor `(N, L, 35)` | Validation Tensor `(N, L, 35)` | Test Tensor `(N, L, 35)` |
| ---: | :--- | ---: | ---: | ---: |
| `36` | 6 hours | `(12770, 36, 35)` | `(2924, 36, 35)` | `(2925, 36, 35)` |
| `72` | 12 hours | `(12734, 72, 35)` | `(2888, 72, 35)` | `(2889, 72, 35)` |
| **`144`** | **~24 hours** | **`(12662, 144, 35)`** | **`(2816, 144, 35)`** | **`(2817, 144, 35)`** |
| `288` | ~48 hours | `(12518, 288, 35)` | `(2672, 288, 35)` | `(2673, 288, 35)` |
| `1008` | ~7 days | `(11798, 1008, 35)` | `(1952, 1008, 35)` | `(1953, 1008, 35)` |

Selected context length: **`L = 144` steps (~24 hours)**, yielding final test tensor shape **`(2817, 144, 35)`**.

---

## 9. Baseline Modeling

Tabular baselines were trained on the finalized `35` features (`12,805` training rows) and evaluated on the validation split (`2,959` rows) in original Wh units (`experiments/baseline_results.csv`):

| Model | Features | Train Samples | Validation MAE (Wh) | Validation RMSE (Wh) | Validation R² | Validation MAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | `35` | `12,805` | `26.6897` | `59.9009` | `0.5784` | `25.8207` |
| Random Forest | `35` | `12,805` | `42.4029` | `79.2188` | `0.2626` | `44.5944` |

Linear Regression provided a strong, fast reference baseline and was retained for final locked test comparison alongside the selected deep-learning model.

---

## 10. Deep Learning Models

All neural models share the same finalized `35`-feature representation, training-only scalers, chronological training (`shuffle=False`), `MSE` loss, `Adam` optimizer, `EarlyStopping` (restoring best validation-loss weights), `ReduceLROnPlateau`, and fixed random seed `42`.

In addition to standalone **LSTM** and **GRU** sweeps, a hybrid **CNN-LSTM** model (`Conv1D(32, kernel_size=3, relu, padding='same') → MaxPooling1D(2) → LSTM(64) → Dropout(0.20) → Dense(32, relu) → Dense(1)`, `30,337` parameters) was evaluated at `L=144` in `notebooks/09_cnn_lstm.ipynb`:

- **CNN-LSTM `L=144` validation:** MAE `27.4860 Wh`, RMSE `59.5898 Wh`, R² `0.5574`, MAPE `26.9361%`

---

## 11. LSTM

Implemented in `notebooks/06_lstm.ipynb` using `Input(L, 35) → LSTM(64) → Dropout(0.20) → Dense(32, relu) → Dense(1)`:

| Model | Sequence Length | Train Samples | Validation Samples | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LSTM_L36` | `36` | `12,770` | `2,924` | `28.8169` | `62.3328` | `0.5224` | `28.6402` |
| **`LSTM_L72`** | **`72`** | **`12,734`** | **`2,888`** | **`29.4597`** | **`62.1248`** | **`0.5304`** | **`29.4449`** |
| `LSTM_L144` | `144` | `12,662` | `2,816` | `29.0975` | `62.3370` | `0.5156` | `27.9799` |
| `LSTM_L288` | `288` | `12,518` | `2,672` | `31.3590` | `63.1060` | `0.5158` | `31.2178` |

Best LSTM configuration by validation RMSE: **`LSTM_L72`** (`62.1248 Wh`).

---

## 12. GRU

Implemented in `notebooks/07_gru.ipynb` using `Input(L, 35) → GRU(64) → Dropout(0.20) → Dense(32, relu) → Dense(1)` under identical experimental controls:

| Model | Sequence Length | Train Samples | Validation Samples | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GRU_L36` | `36` | `12,770` | `2,924` | `28.8159` | `59.2694` | `0.5682` | `28.7407` |
| `GRU_L72` | `72` | `12,734` | `2,888` | `28.9907` | `59.9165` | `0.5632` | `29.2202` |
| **`GRU_L144`** | **`144`** | **`12,662`** | **`2,816`** | **`27.5305`** | **`58.0475`** | **`0.5800`** | **`28.4792`** |
| `GRU_L288` | `288` | `12,518` | `2,672` | `29.0191` | `59.6776` | `0.5670` | `29.2054` |

Every evaluated GRU sequence length achieved lower validation RMSE and higher R² than every evaluated LSTM sequence length. Best unoptimized GRU: **`GRU_L144`** (`58.0475 Wh`).

---

## 13. Controlled GRU Optimization

A **controlled staged hyperparameter search** (not an exhaustive grid search, random search, or globally optimal sweep) evaluated 6 configurations around `GRU_L144` across capacity (`S1_capacity`), dropout (`S2_dropout`), and learning rate (`S3_learning_rate`) (`experiments/gru_optimization_results.csv`):

| Stage | Trial ID | GRU Units | Dropout | LR | Best Epoch | Val MAE (Wh) | Val RMSE (Wh) | Val R² | Val MAPE (%) | Selected |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`S1_capacity`** | **`T01_u32_d20_lr0.001`** | **`32`** | **`0.20`** | **`0.0010`** | **`17`** | **`26.4946`** | **`57.5064`** | **`0.5878`** | **`26.7165`** | **Yes** |
| `S2_dropout` | `T05_u32_d30_lr0.001` | `32` | `0.30` | `0.0010` | `16` | `26.2286` | `57.5367` | `0.5874` | `25.9374` | No |
| `S3_learning_rate` | `T06_u32_d20_lr0.0005` | `32` | `0.20` | `0.0005` | `29` | `26.2477` | `57.6855` | `0.5852` | `25.7405` | No |
| `S1_capacity` | `T02_u64_d20_lr0.001` | `64` | `0.20` | `0.0010` | `8` | `27.5305` | `58.0475` | `0.5800` | `28.4792` | No |
| `S2_dropout` | `T04_u32_d10_lr0.001` | `32` | `0.10` | `0.0010` | `13` | `27.6403` | `58.5717` | `0.5724` | `27.6345` | No |
| `S1_capacity` | `T03_u128_d20_lr0.001` | `128` | `0.20` | `0.0010` | `5` | `27.9325` | `58.7097` | `0.5704` | `28.0601` | No |

Relative to unoptimized `GRU_L144` (`64` units), selected trial **`T01`** (`32` units) reduced validation RMSE by `0.5411 Wh` (`-0.93%`), MAE by `1.0359 Wh` (`-3.76%`), and MAPE by `1.7627 pp`, while increasing R² by `+0.0078`.

---

## 14. Final Model

Selected strictly by **validation RMSE**. The final model and scalers were frozen before final test evaluation, with zero test-driven changes performed.

- **Model:** **`Optimized GRU L=144`** (trial `T01_u32_d20_lr0.001`)
- **Artifact:** `models/gru_optimized_best.keras`
- **Architecture:**
  ```text
  Input(144, 35) -> GRU(32) -> Dropout(0.20) -> Dense(32, relu) -> Dense(1)
  ```
- **Trainable parameters:** `7,713`
- **Hyperparameters:** `gru_units=32`, `dropout=0.20`, `learning_rate=0.001`, `dense_units=32 (ReLU)`, `batch_size=64`, `loss=MSE`, `optimizer=Adam`, `shuffle=False`, `seed=42`
- **Reload consistency:** `max_abs_diff = 0.0 Wh` (tolerance `1e-4 Wh`)

---

## 15. Validation Model Comparison

Ranked by **validation RMSE** (lower is better) from `experiments/final_model_selection.csv`:

| Rank | Model | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) | Selected |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **1** | **Optimized GRU L=144** | **`26.4946`** | **`57.5064`** | **`0.5878`** | `26.7165` | **Yes** |
| 2 | GRU L=144 | `27.5305` | `58.0475` | `0.5800` | `28.4792` | No |
| 3 | CNN-LSTM L=144 | `27.4860` | `59.5898` | `0.5574` | `26.9361` | No |
| 4 | Linear Regression | `26.6897` | `59.9009` | `0.5784` | **`25.8207`** | No |
| 5 | LSTM L=72 | `29.4597` | `62.1248` | `0.5304` | `29.4449` | No |

*Note:* On validation, tabular Linear Regression is evaluated on `2,959` rows whereas sequence models lose the initial `L - 1` rows (`L=72`: `2,888`; `L=144`: `2,816`). On the final locked test evaluation, both models are aligned on the exact same `2,817` target timestamps.

---

## 16. Final Locked Test Evaluation

- **Protocol:** Final locked test evaluation performed using the frozen `models/gru_optimized_best.keras` model and frozen training-fitted scalers (`final_feature_scaler.joblib`, `final_target_scaler.joblib`).
- **Test sequence shape:** `(2817, 144, 35)`
- **Target timestamp range:** `2016-05-08 04:40:00` to `2016-05-27 18:00:00` (`2,817` aligned forecasts)
- **Frozen reference:** Linear Regression evaluated on the exact same `2,817` target timestamps for reference only. No subsequent tuning, model re-selection, or test-driven changes were performed after final test evaluation.

---

## 17. Final Test Results

From `experiments/final_test_results.csv` (original **Wh** units):

| Model | Role | Test Samples | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Optimized GRU L=144** | Selected final model | `2,817` | `28.4500` | **`60.1121`** | **`0.5668`** | `26.3503` |
| Linear Regression | Frozen reference baseline | `2,817` | **`26.8697`** | `60.5276` | `0.5608` | **`23.9350`** |

**Validation → Test generalization (`Optimized GRU L=144`):**
- MAE: `26.4946 → 28.4500 Wh` (`+1.9554 Wh`)
- RMSE: `57.5064 → 60.1121 Wh` (`+2.6057 Wh`)
- R²: `0.5878 → 0.5668` (`-0.0210`)
- MAPE: `26.7165% → 26.3503%` (`-0.3662 pp`)

The optimized GRU narrowly outperformed the Linear Regression reference on final-test RMSE (`-0.4155 Wh`) and R² (`+0.0060`), while Linear Regression achieved lower MAE (`26.8697` vs `28.4500 Wh`) and MAPE (`23.9350%` vs `26.3503%`). The results therefore indicate a modest advantage for the GRU under the primary RMSE-based criterion rather than universal superiority across all metrics.

---

## 18. Evaluation Integrity

The separation between model development and final evaluation enforces the following controls:

- Strict chronological partitioning with no shuffling across time.
- Historical-only predictors and independently shifted targets inside each split.
- Feature and target scalers fitted using eligible training data only.
- Validation data used exclusively for feature ablation, hyperparameter exploration, and model selection.
- Test data excluded from feature selection, hyperparameter tuning, model selection, and scaler fitting.
- The final model and scalers were frozen before final test evaluation, with zero test-driven changes performed.
- Final predictions generated from frozen artifacts and saved for read-only audit.
- Model reload consistency verified with **`0.0 Wh`** maximum absolute prediction difference.

---

## 19. Residual Analysis

Computed over all `2,817` held-out test predictions (`actual_Wh - predicted_Wh`) in `experiments/final_test_predictions.csv`:

| Statistic | Value (Wh) |
| :--- | ---: |
| Mean residual | `-0.4840` |
| Median residual | `-5.6393` |
| Population std (`ddof=0`) | `60.1102` |
| Sample std (`ddof=1`) | `60.1208` |
| Missing / infinite values | `0` / `0` |

The near-zero mean residual indicates limited aggregate bias across the test set. The negative median indicates that the residual distribution is not perfectly symmetric, while the remaining dispersion reflects larger errors around more difficult consumption patterns.

---

## 20. Reproducibility

- A fixed random seed of `42` is used across the modeling workflow where supported by the implementation.
- Pinned environment dependencies in `requirements.txt` (Python `3.12`).
- Chronological splitting and within-split sequence construction are deterministic by design, with metadata JSON tracking for each stage under `data/processed/`.
- SHA-256 verification of the untouched raw CSV across pipeline runs.

---

## 21. Repository Structure

```text
appliance-energy-forecasting/
├── data/
│   ├── raw/                        # Read-only raw CSV (gitignored)
│   └── processed/                  # Processed splits, scalers, metadata JSONs
├── notebooks/                      # Executed notebooks 01–11 (full pipeline)
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_sequence_preparation.ipynb
│   ├── 05_baseline_models.ipynb
│   ├── 06_lstm.ipynb
│   ├── 07_gru.ipynb
│   ├── 08_gru_optimization.ipynb
│   ├── 09_cnn_lstm.ipynb
│   ├── 10_final_model_selection.ipynb
│   └── 11_final_test_evaluation.ipynb
├── src/                            # Modular Python pipeline source code
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_preprocessing.py
│   ├── sequence_builder.py
│   ├── baseline_models.py
│   └── deep_learning_models.py
├── experiments/                    # Experiment CSV logs & final predictions
├── models/                         # Saved Keras/joblib model artifacts (local)
├── figures/                        # EDA, feature, modeling, training, evaluation plots
├── reports/                        # Stage-by-stage technical Markdown reports
├── submission/                     # Final assessment submission PDF
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 22. Setup

```bash
git clone https://github.com/NithushanUthayarasa/appliance-energy-forecasting.git
cd appliance-energy-forecasting

python -m venv .venv
```

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 23. Dataset Setup

Place the raw Appliance Energy Prediction dataset at:

```text
data/raw/energy_data_set.csv
```

The raw file is intentionally excluded from version control and must remain unmodified.

---

## 24. Running the Project

Launch Jupyter to inspect or execute the notebooks in numerical order:

```bash
python -m jupyter notebook
```

Important: `notebooks/11_final_test_evaluation.ipynb` is a read-only audit notebook that inspects the already-generated final test artifacts without retraining, refitting scalers, or re-running inference on the locked test set. All locked final evaluation outputs are preserved directly in `experiments/`, `data/processed/`, `figures/evaluation/`, and `reports/`.

---

## 25. Final Evaluation Artifacts

- `models/gru_optimized_best.keras` *(local frozen model artifact, gitignored)*
- `experiments/final_test_results.csv`
- `experiments/final_test_predictions.csv`
- `figures/evaluation/final_test_actual_vs_predicted.png`
- `figures/evaluation/final_test_residuals.png`
- `reports/final_test_evaluation.md`
- `data/processed/final_test_evaluation_metadata.json` *(local metadata artifact, gitignored)*
- `notebooks/11_final_test_evaluation.ipynb`

---

## 26. Engineering Design Principles

- **Chronology first:** Time order preserved across splitting, feature generation, scaling, training, and evaluation.
- **Leakage prevention by construction:** Independent within-split target shifting, historical-only rolling/lag features, and training-only scalers.
- **Strong baselines before deep learning:** Linear Regression and Random Forest evaluated prior to neural architectures.
- **Reproducible modularity:** Core preprocessing, feature engineering, sequence building, and modeling logic isolated in `src/`.
- **Final locked test evaluation:** Test metrics were generated from the frozen model and scalers, with no subsequent tuning or model re-selection.

---

## 27. Limitations

- **Single residence, ~21-day held-out test window:** Evaluation reflects one household over the held-out May 2016 test period and may not generalize across seasons, climates, or building types.
- **One-step horizon:** Forecasting is limited to `t + 10 minutes`; multi-horizon performance was not evaluated.
- **Staged, narrow optimization:** GRU hyperparameter tuning explored 6 controlled trials rather than an exhaustive search.
- **Spike error sensitivity:** Sharp, unscheduled appliance activations remain difficult to anticipate from lagged environmental and consumption signals alone.
- **MAPE sensitivity:** Low baseline Wh readings inflate relative percentage error metrics.

---

## 28. Future Work

- Multi-step forecasting horizons (e.g., 1-hour and 6-hour ahead) and direct vs. recursive comparisons.
- Rolling-origin cross-validation across multiple seasonal blocks for stronger variance estimates.
- Probabilistic or quantile forecasting to quantify uncertainty during peak appliance spikes.
- Additional exogenous features such as occupancy proxies or high-resolution weather forecasts.
- Model compression and latency profiling if future real-time deployment is explored.

---

## 29. Technology Stack

- **Language:** Python `3.12`
- **Data & Numerics:** `pandas 3.1.2`, `numpy 2.5.5`
- **Classical ML & Persistence:** `scikit-learn`, `joblib 1.6.0`
- **Deep Learning:** `TensorFlow`, `keras 3.16.0`
- **Visualization:** `matplotlib 3.11.2`, `seaborn`
- **Notebooks:** `jupyter 1.1.1`, `ipykernel 7.4.0`

---

## 30. Key Outcomes

- Verified a clean, gap-free `19,735 × 29` multivariate time series and reduced `72` engineered predictors to **`35` validated features**.
- The selected **`Optimized GRU L=144`** achieved the lowest **validation RMSE (`57.5064 Wh`)** among the evaluated candidate models.
- Completed a single locked test evaluation, with the selected GRU achieving `RMSE = 60.1121 Wh`, `R² = 0.5668`, `MAE = 28.4500 Wh`, and `MAPE = 26.3503%` on `2,817` held-out test sequences. Model reload verification produced a maximum prediction difference of **`0.0 Wh`**, while the mean test residual was **`-0.4840 Wh`**.
- Reported an honest trade-off against the frozen Linear Regression baseline: Optimized GRU led on test **RMSE** and **R²**, while Linear Regression led on test **MAE** and **MAPE**.

---

## 31. Author

**Nithushan Uthayarasa**  
Repository: [NithushanUthayarasa/appliance-energy-forecasting](https://github.com/NithushanUthayarasa/appliance-energy-forecasting)
