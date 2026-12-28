# GRU Hyperparameter Optimization

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Notebook:** [08_gru_optimization.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/08_gru_optimization.ipynb)  
**Results CSV:** [gru_optimization_results.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/gru_optimization_results.csv)  
**Metadata:** [gru_optimization_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/gru_optimization_metadata.json)

---

## 1. Objective

Perform a controlled, reproducible hyperparameter optimization of the leading **GRU (`L = 144`)** configuration to test whether adjusting recurrent capacity, dropout regularization, and learning rate improves validation RMSE (Wh) without excessive search cost or data leakage.

## 2. Optimization Design

Rather than an unguided exhaustive grid search, a three-stage sequential search was executed around the baseline GRU configuration (`64` units, `dropout = 0.20`, `lr = 0.001`). Unique `(gru_units, dropout, learning_rate)` combinations were trained once from fresh weights (`6` unique trials total) to avoid redundant CPU computation while covering every stage comparison.

## 3. Data-Split Integrity

- Optimization used **training** (`12,662` sequences) and **validation** (`2,816` sequences) splits only.
- Existing training-only scalers (`final_feature_scaler.joblib`, `final_target_scaler.joblib`) were reused without refitting.
- **Test set status:** `LOCKED — RESERVED FOR FINAL EVALUATION` (`test_used = false`).

## 4. Fixed Hyperparameters

| Parameter | Value |
| :--- | :--- |
| Sequence length | `144` (24 hours) |
| Dense hidden units | `32` (`relu`) |
| Batch size | `64` |
| Maximum epochs | `50` |
| Early stopping | `monitor="val_loss"`, `patience=10`, `restore_best_weights=True` |
| ReduceLROnPlateau | `monitor="val_loss"`, `factor=0.5`, `patience=5`, `min_lr=1e-6` |
| Shuffle | `False` |
| Loss | `mean_squared_error` |
| Random seed | `42` |

## 5. Tuned Hyperparameters

- **GRU units:** `32`, `64`, `128`
- **Dropout:** `0.10`, `0.20`, `0.30`
- **Learning rate:** `0.0005`, `0.001`

## 6. Search Procedure

1. **Stage 1 — Capacity:** Evaluate `32`, `64`, `128` units (`dropout = 0.20`, `lr = 0.001`). Winner: **`32` units** (`RMSE = 57.5064` Wh).
2. **Stage 2 — Dropout:** Evaluate `0.10`, `0.20`, `0.30` (`32` units, `lr = 0.001`). Winner: **`0.20`** (`RMSE = 57.5064` Wh; `0.30` was virtually tied at `57.5367` Wh).
3. **Stage 3 — Learning rate:** Evaluate `0.0005`, `0.001` (`32` units, `dropout = 0.20`). Winner: **`0.001`** (`RMSE = 57.5064` Wh).

Note that `T02_u64_d20_lr0.001` reproduced the exact original `GRU_L144` validation metrics (`MAE = 27.5305` Wh, `RMSE = 58.0475` Wh, `R² = 0.5800`), confirming deterministic reproducibility.

## 7. Trial Results

Sorted by primary selection metric (**validation RMSE**, lower is better):

| Stage | Trial ID | Units | Dropout | LR | Best / Total Epochs | Train Time (s) | Val MAE (Wh) | Val RMSE (Wh) | Val R² | Val MAPE (%) | Selected |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `S1_capacity` | **`T01_u32_d20_lr0.001`** | **`32`** | **`0.20`** | **`0.001`** | `17 / 27` | `177.18` | `26.4946` | **`57.5064`** | **`0.5878`** | `26.7165` | **Yes** |
| `S2_dropout` | `T05_u32_d30_lr0.001` | `32` | `0.30` | `0.001` | `16 / 26` | `234.54` | `26.2286` | `57.5367` | `0.5874` | `25.9374` | No |
| `S3_learning_rate` | `T06_u32_d20_lr0.0005` | `32` | `0.20` | `0.0005` | `29 / 39` | `329.66` | `26.2477` | `57.6855` | `0.5852` | `25.7405` | No |
| `S1_capacity` | `T02_u64_d20_lr0.001` | `64` | `0.20` | `0.001` | `8 / 18` | `150.43` | `27.5305` | `58.0475` | `0.5800` | `28.4792` | No |
| `S2_dropout` | `T04_u32_d10_lr0.001` | `32` | `0.10` | `0.001` | `13 / 23` | `147.67` | `27.6403` | `58.5717` | `0.5724` | `27.6345` | No |
| `S1_capacity` | `T03_u128_d20_lr0.001` | `128` | `0.20` | `0.001` | `5 / 15` | `360.80` | `27.9325` | `58.7097` | `0.5704` | `28.0601` | No |

## 8. Best Configuration

- **Trial ID:** `T01_u32_d20_lr0.001`
- **Architecture:** `Input(144, 35) → GRU(32) → Dropout(0.20) → Dense(32, relu) → Dense(1)`
- **Learning rate:** `0.001` (`Adam`)
- **Best epoch:** `17 / 27` | **Training time:** `177.18 s`
- **Artifact:** `models/gru_optimized_best.keras` (ignored by Git; reload verified within `1e-4`)
- **Residual summary (Wh):** mean `-1.0229`, std `57.4973`

Figures:
- [gru_optimization_training_curves.png](file:///D:/ApplianceEnergy-DeepLearning/figures/training/gru_optimization_training_curves.png)
- [gru_optimization_actual_vs_predicted.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/gru_optimization_actual_vs_predicted.png)
- [gru_optimization_residuals.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/gru_optimization_residuals.png)

## 9. Comparison With Original GRU

| Model | Val MAE (Wh) | Val RMSE (Wh) | Val R² | Val MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Original GRU (`L=144, 64 units`) | `27.5305` | `58.0475` | `0.5800` | `28.4792` |
| **Optimized GRU (`L=144, 32 units`)** | **`26.4946`** | **`57.5064`** | **`0.5878`** | **`26.7165`** |
| **Improvement** | **`-1.0359` Wh** | **`-0.5411` Wh** | **`+0.0078`** | **`-1.7627` pp** |

This represents a **consistent, modest improvement** across every validation metric using a smaller, better-regularized recurrent layer (`32` vs `64` units).

## 10. Comparison With Baseline and LSTM

| Model | Val MAE (Wh) | Val RMSE (Wh) | Val R² | Val MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Linear Regression | `26.6897` | `59.9009` | `0.5784` | **`25.8207`** |
| Best LSTM (`L=72`) | `29.4597` | `62.1248` | `0.5304` | `29.4449` |
| Original GRU (`L=144`) | `27.5305` | `58.0475` | `0.5800` | `28.4792` |
| **Optimized GRU (`L=144, 32 units`)** | **`26.4946`** | **`57.5064`** | **`0.5878`** | `26.7165` |

Figure: [gru_optimization_comparison.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/gru_optimization_comparison.png)

## 11. Interpretation

Within the tested capacity configurations, validation RMSE improved as the GRU size decreased from 128 to 64 to 32 units (`58.7097 → 58.0475 → 57.5064` Wh) and delayed early overfitting (`best_epoch` increased from `5 → 8 → 17`). Lower dropout (`0.10`) degraded performance (`58.5717` Wh), whereas `0.20` and `0.30` performed almost identically (`57.5064` vs `57.5367` Wh, with `0.30` achieving slightly lower MAE at `26.2286` Wh). The lower learning rate (`0.0005`) converged more slowly (`29` epochs) without improving RMSE (`57.6855` Wh).

## 12. Limitations

- Sequential staged search does not inspect all `18` full-grid combinations.
- Optimization relied on a single chronological validation window (`Apr 16 – May 7 2016`).
- Differences among the top three `32`-unit configurations are small (`0.03–0.18` Wh RMSE).
- Generalization to unseen data cannot be claimed until the locked test set is evaluated once.

## 13. Conclusion

A **staged hyperparameter optimization** produced a **modest but consistent improvement** over the original GRU (`RMSE: 58.0475 → 57.5064` Wh, `MAE: 27.5305 → 26.4946` Wh, `R²: 0.5800 → 0.5878`) using a smaller `32`-unit GRU (`dropout = 0.20`, `lr = 0.001`).

The optimized GRU achieved the strongest validation performance among the models evaluated so far and is currently the **leading model candidate** (best-performing GRU configuration on the validation set). However, final model selection remains open because an additional **CNN-LSTM** architecture will be evaluated before the held-out test set is used. The test set remained completely locked and unused throughout optimization.
