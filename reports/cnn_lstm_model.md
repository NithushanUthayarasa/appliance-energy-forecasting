# CNN-LSTM Hybrid Model Experiment

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Module:** [deep_learning_models.py](file:///D:/ApplianceEnergy-DeepLearning/src/deep_learning_models.py)  
**Notebook:** [09_cnn_lstm.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/09_cnn_lstm.ipynb)  
**Results CSV:** [cnn_lstm_results.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/cnn_lstm_results.csv)  
**Metadata:** [cnn_lstm_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/cnn_lstm_metadata.json)

---

## 1. Objective

Evaluate a **CNN-LSTM** hybrid architecture as an additional architecture experiment for one-step-ahead residential appliance energy forecasting (`+10 minutes`). By pairing a `Conv1D` front-end for local temporal pattern extraction with an `LSTM` layer for sequential dependency modeling, this experiment tests whether hybrid feature extraction improves validation performance relative to the current leading candidate (**Optimized GRU `L = 144`**).

Final model selection is **not** performed in this document.

## 2. Experimental Controls

- **Feature set:** Exact finalized `35` selected features (`modeling_preprocessing_metadata.json`)
- **Scaling:** Existing training-only `StandardScaler` artifacts (`final_feature_scaler.joblib`, `final_target_scaler.joblib`); no refitting
- **Sequence length:** Fixed `L = 144` (24-hour lookback) for fair architecture comparison
- **Forecast horizon:** `+10 minutes` (`target_Appliances_t_plus_10m`)
- **Data samples:** `12,662` training sequences | `2,816` validation sequences
- **Test-set policy:** `LOCKED — NOT LOADED OR USED` (`test_used = false`)

## 3. Architecture & Training Protocol

- `Input(144, 35)`
- `Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")`
- `MaxPooling1D(pool_size=2)` *(halves temporal length `144 → 72`)*
- `LSTM(64)`
- `Dropout(0.20)`
- `Dense(32, activation="relu")`
- `Dense(1)` (linear output)

- **Total trainable parameters:** `30,337`
- **Optimizer:** `Adam(learning_rate=0.001)` | **Loss:** `mean_squared_error`
- **Batch size:** `64` | **Max epochs:** `50` | **Shuffle:** `False` | **Seed:** `42`
- **Callbacks:** `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)`
- **Environment:** Python `3.12.10`, TensorFlow `2.22.1`, Device `/physical_device:CPU:0`

## 4. Validation Results

Metrics calculated in original **Wh** units after inverse-transforming predictions via `final_target_scaler.joblib`:

| Metric | Value |
| :--- | ---: |
| **MAE** | `27.4860` Wh |
| **RMSE** | `59.5898` Wh |
| **R²** | `0.5574` |
| **MAPE** *(secondary)* | `26.9361%` |
| **Best / Total Epochs** | `9 / 19` |
| **Training Time** | `124.83 s` |
| **Residual Mean / Std** | `1.2578` / `59.5765` Wh |

**Model reload verification:** `models/cnn_lstm_best.keras` reloaded cleanly and reproduced validation predictions with `max_abs_diff = 0.0 Wh` (tolerance `1e-4`, **PASS**).

Figures:
- [cnn_lstm_training_curves.png](file:///D:/ApplianceEnergy-DeepLearning/figures/training/cnn_lstm_training_curves.png)
- [cnn_lstm_actual_vs_predicted.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/cnn_lstm_actual_vs_predicted.png)
- [cnn_lstm_residuals.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/cnn_lstm_residuals.png)

## 5. Comparison Against Existing Models

All values are validation-split results taken directly from existing experiment logs (no previous models were retrained):

| Model | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Linear Regression | `26.6897` | `59.9009` | `0.5784` | **`25.8207`** |
| LSTM (`L = 72`) | `29.4597` | `62.1248` | `0.5304` | `29.4449` |
| GRU (`L = 144`) | `27.5305` | `58.0475` | `0.5800` | `28.4792` |
| **Optimized GRU (`L = 144`)** | **`26.4946`** | **`57.5064`** | **`0.5878`** | `26.7165` |
| CNN-LSTM (`L = 144`) | `27.4860` | `59.5898` | `0.5574` | `26.9361` |

Figure: [cnn_lstm_comparison.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/cnn_lstm_comparison.png)

## 6. Interpretation & Limitations

- Adding `Conv1D + MaxPooling1D` before the LSTM substantially improved validation performance relative to the standalone `LSTM L72` baseline (`-2.5350` Wh RMSE, `-1.9737` Wh MAE, `+0.0270` R²) and slightly lowered RMSE below Linear Regression (`59.5898` vs `59.9009` Wh). It also trained faster than standalone `LSTM_L144` (`124.83 s` vs `181.88 s`).
- However, `CNN-LSTM L144` did **not** outperform either GRU configuration (`+1.5423` Wh worse RMSE than `GRU L144`, and `+2.0834` Wh worse RMSE than `Optimized GRU L144`).
- **Limitations:** Only a single baseline CNN-LSTM configuration (`32` filters, kernel `3`, pool `2`, `LSTM(64)`) was evaluated at `L = 144`; no CNN-LSTM hyperparameter tuning or multi-horizon sweep was performed. No generalization claim to unseen test data is made here.

## 7. Conclusion

CNN-LSTM (`L = 144`) achieved `MAE = 27.4860 Wh`, `RMSE = 59.5898 Wh`, `R² = 0.5574`, and `MAPE = 26.9361%` on the validation split — improving over standalone LSTM and slightly improving RMSE over Linear Regression, while trailing the GRU models. **`Optimized GRU L144` remains the leading model candidate** (`RMSE = 57.5064 Wh`, `MAE = 26.4946 Wh`, `R² = 0.5878`). Final model selection remains pending until all planned validation comparisons are reviewed, and the test set remains completely untouched.
