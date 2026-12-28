# LSTM Model Development

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Module:** [deep_learning_models.py](file:///D:/ApplianceEnergy-DeepLearning/src/deep_learning_models.py)  
**Notebook:** [06_lstm.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/06_lstm.ipynb)  
**Results CSV:** [lstm_results.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/lstm_results.csv)  
**Metadata:** [lstm_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/lstm_metadata.json)

---

## 1. Objective

Implement and validate the first deep-learning sequence forecasting model (**LSTM**) for predicting residential appliance energy consumption 10 minutes ahead (`target_Appliances_t_plus_10m`). LSTM networks are designed to capture sequential dependencies through gated memory cells, providing a natural deep-learning candidate for multivariate time-series forecasting.

## 2. Input Data

- **Feature set:** Exact finalized `35` selected features (`modeling_preprocessing_metadata.json`)
- **Scaling:** Existing training-only `StandardScaler` artifacts (`final_feature_scaler.joblib`, `final_target_scaler.joblib`); no refitting performed
- **Target:** `target_Appliances_t_plus_10m` (trained in standardized space; inverse-transformed back to **Wh** prior to metric computation)
- **Forecast horizon:** `+10 minutes`
- **Test-set policy:** `test_model_ready.csv` was **not** loaded, inspected, or used

## 3. Sequence Lengths

Candidate horizons evaluated using conservative within-split sequences (`src/sequence_builder.py`):

| Length (`L`) | Horizon | Status | Train Samples | Validation Samples |
| ---: | :--- | :--- | ---: | ---: |
| `36` | 6 hours | Evaluated | `12,770` | `2,924` |
| `72` | 12 hours | Evaluated | `12,734` | `2,888` |
| `144` | 24 hours | Evaluated | `12,662` | `2,816` |
| `288` | 48 hours | Evaluated | `12,518` | `2,672` |
| `1008` | 7 days | Omitted | — | — |

`L = 1008` was omitted on CPU due to high computational cost (`11,798 × 1,008 × 35` tensor) and the loss of `1,007` validation samples (`34%` of the validation split).

## 4. LSTM Architecture

A clean baseline recurrent architecture was used across all evaluated sequence lengths:

- `Input(sequence_length, 35)`
- `LSTM(64)`
- `Dropout(0.20)`
- `Dense(32, activation="relu")`
- `Dense(1)` (linear output)

Training settings:

- **Optimizer:** `Adam(learning_rate=0.001)`
- **Loss:** `mean_squared_error` (monitoring `mae`)
- **Batch size:** `64` | **Max epochs:** `50`
- **Callbacks:** `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)`
- **Environment:** Python `3.12.10`, TensorFlow `2.22.1`, Device: `/physical_device:CPU:0`, Seed: `42`

## 5. Training Procedure

- **Chronological training:** `shuffle=False` for every sequence-length run.
- **Leakage prevention:** Scalers fitted strictly on training data; sequences constructed independently within each split; validation loss used exclusively for early stopping, LR reduction, and sequence-length selection.
- **Model persistence:** Best validation LSTM (`L = 72`) saved to `models/lstm_best.keras` and verified by reloading and matching validation predictions within `1e-4`.

## 6. Results

Best validation LSTM (**`LSTM_L72`**, `72` steps = 12 hours, best epoch `16 / 26`):

- **Validation MAE:** `29.4597` Wh
- **Validation RMSE:** `62.1248` Wh
- **Validation R²:** `0.5304`
- **Validation MAPE:** `29.4449%` *(secondary metric; sensitive to low baseline loads)*
- **Residual mean:** `-2.3162` Wh | **Residual std:** `62.0816` Wh

## 7. Sequence-Length Comparison

All metrics reported in original **Wh** units on the validation split:

| Model | `L` | Train Samples | Val Samples | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) | Best / Total Epochs | Train Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `LSTM_L36` | `36` | `12,770` | `2,924` | `28.8169` | `62.3328` | `0.5224` | `28.6402` | `7 / 17` | `50.16` |
| **`LSTM_L72`** | **`72`** | **`12,734`** | **`2,888`** | `29.4597` | **`62.1248`** | **`0.5304`** | `29.4449` | `16 / 26` | `152.05` |
| `LSTM_L144` | `144` | `12,662` | `2,816` | `29.0975` | `62.3370` | `0.5156` | `27.9799` | `10 / 20` | `181.88` |
| `LSTM_L288` | `288` | `12,518` | `2,672` | `31.3590` | `63.1060` | `0.5158` | `31.2178` | `7 / 17` | `471.24` |

## 8. Baseline Comparison

Comparison against the existing Linear Regression baseline (`experiments/baseline_results.csv`, validation split only):

| Model | MAE (Wh) | RMSE (Wh) | R² |
| :--- | ---: | ---: | ---: |
| **Linear Regression** | **`26.6897`** | **`59.9009`** | **`0.5784`** |
| LSTM (`L = 72`, untuned) | `29.4597` | `62.1248` | `0.5304` |

Figure: [lstm_vs_baseline_comparison.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/lstm_vs_baseline_comparison.png)

## 9. Training Behavior

All four LSTM configurations converged and triggered `EarlyStopping` well before the 50-epoch cap (`17–26` epochs trained), restoring the lowest validation-loss weights. Longer windows (`L = 288`) stopped earliest (`best_epoch = 7`) and produced the highest validation error while taking over `9×` longer to train than `L = 36`.

Figures:
- [lstm_training_curves.png](file:///D:/ApplianceEnergy-DeepLearning/figures/training/lstm_training_curves.png)
- [lstm_actual_vs_predicted.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/lstm_actual_vs_predicted.png)
- [lstm_residuals.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/lstm_residuals.png)

## 10. Limitations

- **Untuned baseline architecture:** Only a single fixed capacity (`64` LSTM units, `Dropout(0.20)`, `lr=0.001`) was evaluated before hyperparameter optimization.
- **CPU compute cost:** Long sequences (`L = 288` took `471.24` s) are expensive on CPU, motivating omission of `L = 1008`.
- **Slightly varying validation counts:** Within-split boundary resets yield `L - 1` fewer validation samples for longer sequence lengths.
- **Dataset span and seasonal drift:** Only ~4.5 months (`Jan–May 2016`) from a single residence are available, creating a winter-to-spring distribution shift between training and validation.

## 11. Conclusion

On the validation split, the **untuned LSTM (`L = 72`) did not surpass the Linear Regression baseline** (`RMSE = 62.1248` vs `59.9009` Wh; `MAE = 29.4597` vs `26.6897` Wh; `R² = 0.5304` vs `0.5784`). Because the engineered `35`-feature set already encodes lagged targets (`lag_1` through `lag_1008`), rolling summaries, and cyclical time variables, a parsimonious linear model captures the strong short-term autoregressive signal effectively. These results motivate comparing a lighter recurrent architecture (**GRU**) and conducting controlled hyperparameter optimization before final locked test evaluation.
