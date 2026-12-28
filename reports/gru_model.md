# GRU Model Development

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Module:** [deep_learning_models.py](file:///D:/ApplianceEnergy-DeepLearning/src/deep_learning_models.py)  
**Notebook:** [07_gru.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/07_gru.ipynb)  
**Results CSV:** [gru_results.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/gru_results.csv)  
**Metadata:** [gru_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/gru_metadata.json)

---

## 1. Objective

Implement and validate a **GRU (Gated Recurrent Unit)** forecasting model under the exact same experimental protocol as the LSTM baseline to enable a fair architectural comparison across **Linear Regression**, **LSTM**, and **GRU**. GRU uses a simpler recurrent gating structure than LSTM, making it a useful alternative architecture for multivariate time-series forecasting. Its validation performance and training speed are evaluated empirically under the same experimental protocol.

## 2. Experimental Controls

Every experimental setting matches the LSTM baseline:

- **Feature set:** Exact finalized `35` selected features (`modeling_preprocessing_metadata.json`)
- **Scaling:** Existing training-only `StandardScaler` artifacts (`final_feature_scaler.joblib`, `final_target_scaler.joblib`); no refitting
- **Forecast horizon:** `+10 minutes` (`target_Appliances_t_plus_10m`)
- **Sequence lengths:** `36` (6 h), `72` (12 h), `144` (24 h), `288` (48 h) — `L = 1008` omitted for consistency with LSTM due to CPU compute cost and 34% validation-sample loss
- **Training protocol:** `batch_size = 64`, `max_epochs = 50`, `Adam(learning_rate=0.001)`, `loss = mean_squared_error`, `shuffle = False`, `SEED = 42`
- **Callbacks:** `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)`
- **Test-set policy:** `test_model_ready.csv` was **not** loaded or used

## 3. GRU Architecture

- `Input(sequence_length, 35)`
- `GRU(64)`
- `Dropout(0.20)`
- `Dense(32, activation="relu")`
- `Dense(1)` (linear output)

Environment: Python `3.12.10`, TensorFlow `2.22.1`, Device `/physical_device:CPU:0`, Seed `42`. Each sequence length was trained from a fresh GRU model.

## 4. Sequence-Length Results

All validation metrics computed in original **Wh** units after inverse-transforming predictions via `final_target_scaler.joblib`:

| Model | `L` | Train Samples | Val Samples | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) | Best / Total Epochs | Train Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `GRU_L36` | `36` | `12,770` | `2,924` | `28.8159` | `59.2694` | `0.5682` | `28.7407` | `8 / 18` | `34.23` |
| `GRU_L72` | `72` | `12,734` | `2,888` | `28.9907` | `59.9165` | `0.5632` | `29.2202` | `6 / 16` | `51.75` |
| **`GRU_L144`** | **`144`** | **`12,662`** | **`2,816`** | **`27.5305`** | **`58.0475`** | **`0.5800`** | **`28.4792`** | `8 / 18` | `105.89` |
| `GRU_L288` | `288` | `12,518` | `2,672` | `29.0191` | `59.6776` | `0.5670` | `29.2054` | `11 / 21` | `282.49` |

Selected configuration (lowest validation RMSE): **`GRU_L144`** (`24`-hour lookback).

## 5. LSTM vs GRU

Under identical experimental controls, every evaluated GRU sequence length achieved lower validation RMSE and higher validation R² than every evaluated LSTM sequence length, while also training faster.

- **Best GRU (`L = 144`):** `RMSE = 58.0475` Wh, `MAE = 27.5305` Wh, `R² = 0.5800`, `105.89 s`
- **Best LSTM (`L = 72`):** `RMSE = 62.1248` Wh, `MAE = 29.4597` Wh, `R² = 0.5304`, `152.05 s`
- **Difference (`GRU − LSTM`):** `-4.0773` Wh RMSE, `-1.9292` Wh MAE, `+0.0496` R², `30%` faster training

At the identical window `L = 144`: `GRU_L144` achieved `58.0475` Wh RMSE (`105.89 s`) vs `LSTM_L144` at `62.3370` Wh RMSE (`181.88 s`).

## 6. Linear Regression vs LSTM vs GRU

Validation comparison table (primary metric: RMSE; test set untouched):

| Model | Input / Sequence | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) | Train Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | tabular (`35`) | **`26.6897`** | `59.9009` | `0.5784` | **`25.8207`** | `0.0333` |
| LSTM (`L = 72`) | `72 × 35` (12 h) | `29.4597` | `62.1248` | `0.5304` | `29.4449` | `152.05` |
| **GRU (`L = 144`)** | **`144 × 35` (24 h)** | `27.5305` | **`58.0475`** | **`0.5800`** | `28.4792` | `105.89` |

`GRU (L = 144)` achieved the **lowest validation RMSE (`58.0475` Wh, `-1.8534` Wh vs Linear Regression)**, highest **R² (`0.5800`, `+0.0016` marginal gain)**, and smallest residual mean bias (`0.9452` Wh vs `2.3435` Wh for Linear Regression and `-2.3162` Wh for LSTM). Linear Regression retained a lower validation **MAE (`26.6897` Wh vs `27.5305` Wh)** and secondary MAPE (`25.8207%` vs `28.4792%`), indicating GRU reduced larger spike errors while Linear Regression remained slightly tighter on typical low-load steps.

Figure: [gru_vs_baselines.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/gru_vs_baselines.png)

## 7. Training Behavior

All four GRU runs converged smoothly and triggered `EarlyStopping` within `16–21` epochs. For `GRU_L144`, best validation loss occurred at epoch `8` (`18` epochs run total, `105.89 s`). Saved model (`models/gru_best.keras`) reloaded cleanly and reproduced validation predictions within `1e-4`.

Figures:
- [gru_training_curves.png](file:///D:/ApplianceEnergy-DeepLearning/figures/training/gru_training_curves.png)
- [gru_actual_vs_predicted.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/gru_actual_vs_predicted.png)
- [gru_residuals.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/gru_residuals.png)

## 8. Limitations

- Baseline single-layer architecture (`64` units, `Dropout(0.20)`, `lr=0.001`) has not yet undergone controlled hyperparameter optimization.
- Within-split sequence resets cause slightly different validation sample counts across `L` (`2,924` at `L = 36` vs `2,816` at `L = 144` vs `2,672` at `L = 288`).
- `L = 1008` was omitted on CPU due to compute cost and 34% validation-sample loss.
- Dataset spans ~4.5 months (`Jan–May 2016`) from one residence; generalization to unseen test data is not claimed until final locked test evaluation.

## 9. Conclusion

Under identical controlled conditions, **GRU outperformed LSTM across all four evaluated sequence lengths** on both accuracy and CPU training speed. **`GRU (L = 144)`** achieved the best overall **validation RMSE (`58.0475` Wh)** and **R² (`0.5800`)**, improving upon Linear Regression RMSE by `1.8534` Wh (while Linear Regression remained slightly lower on MAE: `26.6897` vs `27.5305` Wh). These results justify focusing subsequent controlled hyperparameter optimization on the GRU architecture (with `L = 144` as the leading candidate) before final locked test evaluation.
