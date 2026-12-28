# Baseline Model Development

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Module:** [baseline_models.py](file:///D:/ApplianceEnergy-DeepLearning/src/baseline_models.py)  
**Notebook:** [05_baseline_models.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/05_baseline_models.ipynb)  
**Results CSV:** [baseline_results.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/baseline_results.csv)  
**Metadata:** [baseline_model_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/baseline_model_metadata.json)

---

## 1. Objective

Establish reproducible, leakage-safe non-deep-learning baseline benchmarks before implementing LSTM, GRU, and CNN-LSTM models. Comparing subsequent deep-learning architectures against strong tabular baselines ensures added model complexity is justified by measurable validation gains.

## 2. Data Used

| Split | Rows | Input Features | Target | Date Range |
| :--- | ---: | ---: | :--- | :--- |
| **Train** | `12,805` | `35` (standardized) | `target_Appliances_t_plus_10m` | `2016-01-18 17:00:00` → `2016-04-16 15:00:00` |
| **Validation** | `2,959` | `35` (standardized) | `target_Appliances_t_plus_10m` | `2016-04-16 15:20:00` → `2016-05-07 04:20:00` |
| **Test** | — | — | — | **Reserved — not loaded or used** |

Input features match the finalized `35`-feature set documented in `data/processed/modeling_preprocessing_metadata.json`. Columns `date`, `target_Appliances_t_plus_10m`, and `target_Appliances_t_plus_10m_scaled` are excluded from the input matrix.

## 3. Leakage Prevention

- **Chronological split:** Temporal order is preserved strictly with zero shuffling or random splitting.
- **Training-only model fitting:** Both models are fitted exclusively on `train_model_ready.csv` (`12,805` rows).
- **Existing training-fitted scalers:** Predictions are generated in standardized target space and inverse-transformed back into original **Wh** units via `final_target_scaler.joblib` prior to metric calculation. No scalers were refitted.
- **Validation-only model comparison:** Model selection uses validation metrics only.
- **Test-set protection:** `test_model_ready.csv` is never loaded inside `src/baseline_models.py` or `notebooks/05_baseline_models.ipynb`.

## 4. Linear Regression

- **Estimator:** `sklearn.linear_model.LinearRegression()` (default settings)
- **Artifact:** `models/linear_regression_baseline.joblib`
- **Training time:** `0.0333` seconds
- **Validation results (Wh):** `MAE = 26.6897`, `RMSE = 59.9009`, `R² = 0.5784`, `MAPE = 25.8207%`

## 5. Random Forest

- **Estimator:** `sklearn.ensemble.RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)` (untuned baseline)
- **Artifact:** `models/random_forest_baseline.joblib`
- **Training time:** `9.3520` seconds
- **Validation results (Wh):** `MAE = 42.4029`, `RMSE = 79.2188`, `R² = 0.2626`, `MAPE = 44.5944%`

Top feature importances (MDI — model-specific predictive contribution, not causal evidence): `Appliances` (`0.6034`), `Appliances_lag_1` (`0.0348`), `hour_sin` (`0.0204`), `Appliances_rolling_std_18` (`0.0192`), `Appliances_rolling_mean_18` (`0.0175`), `hour_cos` (`0.0168`), `Appliances_rolling_std_6` (`0.0158`). Complete ranked table saved to [random_forest_feature_importance.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/random_forest_feature_importance.csv).

Figure: [random_forest_feature_importance.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/random_forest_feature_importance.png)

## 6. Baseline Comparison

Primary ranking metrics: **RMSE** (lower is better), **MAE** (lower is better), and **R²** (higher is better). `MAPE` is included for completeness but must be interpreted cautiously due to low-consumption baseline periods.

| Model | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) | Train Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | **`26.6897`** | **`59.9009`** | **`0.5784`** | **`25.8207`** | `0.0333` |
| Random Forest (`n=300`, untuned) | `42.4029` | `79.2188` | `0.2626` | `44.5944` | `9.3520` |

Figure: [baseline_model_comparison.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/baseline_model_comparison.png)

## 7. Error Analysis

For the selected validation baseline (**Linear Regression**):

- **Residual mean:** `2.3435` Wh (small overall bias, slight under-prediction on average)
- **Residual std:** `59.8550` Wh
- **MAE:** `26.6897` Wh | **RMSE:** `59.9009` Wh

The large gap between `RMSE` (`59.9009` Wh) and `MAE` (`26.6897` Wh) indicates that squared error is heavily driven by sharp, transient appliance consumption spikes where linear extrapolation lags sudden demand jumps.

Figures:
- [baseline_actual_vs_predicted.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/baseline_actual_vs_predicted.png) *(contiguous 7-day validation window: `2016-04-16 15:20:00` to `2016-04-23 15:10:00`, `1,008` observations)*
- [baseline_residuals.png](file:///D:/ApplianceEnergy-DeepLearning/figures/evaluation/baseline_residuals.png)

## 8. Baseline Conclusion

**Linear Regression** is the clear validation baseline winner (`RMSE = 59.9009` Wh, `MAE = 26.6897` Wh, `R² = 0.5784`), substantially outperforming the untuned `RandomForestRegressor` (`RMSE = 79.2188` Wh, `MAE = 42.4029` Wh, `R² = 0.2626`) while training nearly 280× faster.

Two factors explain this gap on the chronological split:
1. Strong short-term autoregressive persistence in `Appliances` is captured cleanly by a linear model.
2. Unconstrained decision trees (`max_depth=None`) partition heavily on winter/early-spring environmental features (`Jan–Apr`) and generalize poorly across the seasonal shift into warmer late-spring validation weeks (`Apr 16 – May 7`).

Linear Regression (`RMSE = 59.9009` Wh, `MAE = 26.6897` Wh, `R² = 0.5784`) therefore serves as the primary reference benchmark for upcoming LSTM, GRU, and CNN-LSTM sequence models.

## 9. Test-Set Policy

The test set (`data/processed/test_model_ready.csv`) remains completely untouched and reserved for final locked evaluation after deep-learning model selection and hyperparameter optimization are completed.
