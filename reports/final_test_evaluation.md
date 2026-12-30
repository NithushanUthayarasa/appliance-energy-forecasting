# Final Locked Test-Set Evaluation

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Selected Model:** `Optimized GRU L=144` (`models/gru_optimized_best.keras`)  
**Results CSV:** [final_test_results.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/final_test_results.csv)  
**Predictions CSV:** [final_test_predictions.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/final_test_predictions.csv)  
**Metadata:** [final_test_evaluation_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/final_test_evaluation_metadata.json)

---

## 1. Final Selected Model

The final forecasting model was selected **exclusively from validation performance** prior to unlocking the test set (see [final_model_selection.md](file:///D:/ApplianceEnergy-DeepLearning/reports/final_model_selection.md)):

- **Model:** **`Optimized GRU L=144`**
- **Architecture:** `Input(144, 35) → GRU(32) → Dropout(0.20) → Dense(32, relu) → Dense(1)` (`7,713` trainable parameters)
- **Training configuration:** `Adam(learning_rate=0.001)`, `MSE` loss, `batch_size=64`, `shuffle=False`, `SEED=42`
- **Artifacts reused without refitting:** `final_feature_scaler.joblib`, `final_target_scaler.joblib`, `models/gru_optimized_best.keras`

No retraining, hyperparameter tuning, scaler refitting, or test-based model selection occurred in this evaluation.

## 2. Test-Set Protocol & Integrity

- **Test usage:** `test_used = true` (first and only intentional evaluation on the held-out test split)
- **Test sequence shape:** `(2817, 144, 35)` | **Target count:** `2,817`
- **Target timestamp range:** `2016-05-08 04:40:00` to `2016-05-27 18:00:00`
- **Data hygiene verified:** zero NaNs, zero infinities, strict separation after train/validation timestamps, exact `+10 minute` target alignment
- **Model reload verification:** `max_abs_diff = 0.000000e+00 Wh` (tolerance `1e-4 Wh`, **PASS**)
- **Raw dataset integrity:** `11,979,363` bytes | SHA-256 `2820BF712AD0275CB18B85A05250926100D8E65EBB9F4D2D016CA91EA152A25D` (**PASS**)

## 3. Final Test Metrics

All metrics computed in original physical units (**Wh**) after inverse-transforming predictions and targets via `final_target_scaler.joblib`:

| Model | Role | Test Samples | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Optimized GRU L=144** | Selected final model | `2,817` | `28.4500` | **`60.1121`** | **`0.5668`** | `26.3503` |
| Linear Regression | Frozen reference baseline | `2,817` | **`26.8697`** | `60.5276` | `0.5608` | **`23.9350`** |

Both models were evaluated on the exact same `2,817` target timestamps without retraining or refitting. The Linear Regression baseline comparison is reported strictly for reference and does not alter the pre-selected model.

## 4. Validation vs Test Comparison (`Optimized GRU L=144`)

| Metric | Validation | Final Test | Difference (Test − Val) |
| :--- | ---: | ---: | ---: |
| **MAE (Wh)** | `26.4946` | `28.4500` | `+1.9554` |
| **RMSE (Wh)** | `57.5064` | `60.1121` | `+2.6057` |
| **R²** | `0.5878` | `0.5668` | `-0.0210` |
| **MAPE (%)** *(contextual)* | `26.7165%` | `26.3503%` | `-0.3662 pp` |

Residual summary on the test set: **mean = `-0.4840 Wh`**, **median = `-5.6393 Wh`**, **std = `60.1102 Wh`**.

Figures:
- [final_test_actual_vs_predicted.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/final_test_actual_vs_predicted.png) *(contiguous 7-day window: `2016-05-08 04:40:00` to `2016-05-15 04:30:00`, `1,008` of `2,817` observations)*
- [final_test_residuals.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/final_test_residuals.png)

## 5. Generalization Assessment

The held-out test metrics track validation performance closely (`RMSE: 57.5064 → 60.1121 Wh`, `R²: 0.5878 → 0.5668`), with near-zero mean residual bias (`-0.4840 Wh`). On the unseen test window, `Optimized GRU L=144` retained a small advantage over the frozen `Linear Regression` baseline on the primary metric **RMSE (`60.1121` vs `60.5276 Wh`, `-0.4155 Wh`)** and **R² (`0.5668` vs `0.5608`, `+0.0060`)**.

At the same time, the frozen `Linear Regression` baseline achieved lower test **MAE (`26.8697` vs `28.4500 Wh`)** and contextual **MAPE (`23.9350%` vs `26.3503%`)**. This pattern suggests that the GRU mitigated some larger prediction errors penalized heavily by RMSE, while the linear model produced slightly tighter errors during typical low-load periods.

## 6. Limitations

- Results reflect a **single held-out chronological test window** (~20 days in May 2016) from a single residence.
- **No repeated test evaluation** or **test-based tuning** was performed.
- **MAPE** is reported strictly as a contextual metric because low baseline appliance readings amplify relative percentage errors.
- Reported metrics characterize performance under this specific dataset and experimental protocol rather than across arbitrary households or seasons.

## 7. Conclusion

The frozen **`Optimized GRU L=144`** model generalized consistently from validation (`RMSE = 57.5064 Wh`, `R² = 0.5878`) to the untouched test set (`RMSE = 60.1121 Wh`, `R² = 0.5668`, `MAE = 28.4500 Wh`, `MAPE = 26.3503%`), narrowly outperforming the frozen Linear Regression baseline on the primary metric (RMSE) and R² while trailing it on MAE and MAPE.
