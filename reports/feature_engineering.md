# Feature Engineering

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Module:** [feature_engineering.py](file:///D:/ApplianceEnergy-DeepLearning/src/feature_engineering.py)  
**Notebook:** [03_feature_engineering.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/03_feature_engineering.ipynb)  
**Ablation Results:** [feature_ablation_results.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/feature_ablation_results.csv)  
**Metadata:** [feature_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/feature_metadata.json)

---

## 1. Objective

Design, construct, evaluate, and validate a leakage-safe feature set for predicting household appliance energy consumption 10 minutes into the future (`target_Appliances_t_plus_10m`). This work covers time-based features, cyclical encodings, historical lagged targets, shifted rolling statistics, temperature–humidity interactions, indoor–outdoor domain features, redundancy inspection, training-only feature selection, and controlled validation ablation.

## 2. Feature Engineering Strategy

Feature engineering operates on the unscaled physical-unit chronological splits generated during preprocessing (`train_preprocessed.csv`: `13,813 × 30`, `validation_preprocessed.csv`: `2,959 × 30`, `test_preprocessed.csv`: `2,960 × 30`). Existing scalers (`feature_scaler.joblib`, `target_scaler.joblib`) and raw data (`data/raw/energy_data_set.csv`) remain unmodified.

To preserve exact 10-minute lag alignment across split boundaries without altering targets or exposing future observations, target lags and shifted rolling statistics are computed on the continuous read-only `Appliances` timeline strictly using past timestamps (`<= t - 10 min`) and aligned onto each split by exact timestamp `date`. Only the initial `1,008` rows of the training split lack 7-day history for `Appliances_lag_1008` and are dropped:

| Split | Rows Before History Drop | Rows After History Drop | Dropped |
| :--- | ---: | ---: | ---: |
| **Train** | `13,813` | `12,805` | `1,008` |
| **Validation** | `2,959` | `2,959` | `0` |
| **Test** | `2,960` | `2,960` | `0` |

## 3. Time-Based Features

The raw CSV does not contain `NSM`, `WeekStatus`, or `Day_of_week`. Twelve calendar and cyclical features are derived directly from `date`:

- **Calendar equivalents:** `seconds_since_midnight` (`NSM` equivalent), `day_of_week` (`Day_of_week` equivalent, `0` = Monday to `6` = Sunday), `is_weekend` (`WeekStatus` equivalent), `hour`, `minute`, `day_of_month`, `month`, `week_of_year`.
- **Cyclical encodings:** `hour_sin`, `hour_cos` (24-hour period using `seconds_since_midnight / 86400`), `day_of_week_sin`, `day_of_week_cos` (7-day period).

Cyclical encoding preserves periodic adjacency: for example, `23:50` and `00:00` are 10 minutes apart in time, whereas raw hour values `23` and `0` appear numerically distant.

## 4. Lag Features

Guided by EDA autocorrelation analysis, nine strictly historical target lags (`shift(k)`, `k >= 1`) are constructed:

`Appliances_lag_1` (10 min), `Appliances_lag_3` (30 min), `Appliances_lag_6` (1 h), `Appliances_lag_12` (2 h), `Appliances_lag_18` (3 h), `Appliances_lag_36` (6 h), `Appliances_lag_72` (12 h), `Appliances_lag_144` (24 h), `Appliances_lag_1008` (7 days).

No future target values are referenced by any lag feature.

## 5. Rolling Window Features

Four historical rolling statistics capture recent demand level and volatility over 1-hour (`6` steps) and 3-hour (`18` steps) windows:

- `Appliances_rolling_mean_6`, `Appliances_rolling_std_6`
- `Appliances_rolling_mean_18`, `Appliances_rolling_std_18`

Every rolling statistic uses `shift(1).rolling(window)` so the observation at timestamp `t` is excluded from its own rolling window.

## 6. Interaction Features

Ten temperature × relative-humidity interactions provide joint thermal–humidity representations:

`T1_x_RH1` … `T9_x_RH9`, `T_out_x_RH_out`.

## 7. Domain-Specific Features

Nine indoor–outdoor temperature gradients characterize thermal differentials between monitored rooms and external weather conditions:

`T1_minus_T_out` … `T9_minus_T_out`.

Combined with the `28` base numeric columns, this produces **`72` candidate features**.

## 8. Feature Redundancy Analysis

Pairwise collinearity (`|r| >= 0.90`) was inspected strictly on the training split. As expected from EDA, exact duplicate random variables (`rv1 == rv2`), indoor–outdoor sensor pairs (`T6` vs `T_out`), and derived temperature × humidity or temperature-difference features introduce strong multicollinearity. Rather than dropping features arbitrarily from correlation alone, redundancy is addressed jointly with feature importance and validation ablation.

## 9. Feature Selection

Two complementary methods were executed strictly on the **training split** (test set completely untouched):

1. **Pearson correlation ranking** (`|r|` with `target_Appliances_t_plus_10m`).
2. **Tree-based feature importance** (`RandomForestRegressor`, `n_estimators = 200`, `random_state = 42`, `n_jobs = -1`).

Visualization: [rf_feature_importance_top20.png](file:///D:/ApplianceEnergy-DeepLearning/figures/features/rf_feature_importance_top20.png)

## 10. Feature Ablation

Progressive feature groups were evaluated on the **validation split** using a controlled `LinearRegression` model with a training-only `StandardScaler`. The test set was never used.

| Feature Group | Features | Validation MAE (Wh) | Validation RMSE (Wh) | Validation R² |
| :--- | ---: | ---: | ---: | ---: |
| `A_base` | `28` | `28.5881` | `61.8700` | `0.5502` |
| `B_base_plus_time` | `40` | `29.5702` | `61.9389` | `0.5492` |
| `C_base_time_lag` | `49` | `28.7338` | `60.3876` | `0.5715` |
| `D_base_time_lag_rolling` | `53` | `28.6129` | `60.0753` | `0.5759` |
| `E_all_candidate_features` | `72` | `28.1871` | `60.0002` | `0.5770` |
| **`F_selected_final`** | **`35`** | **`26.6897`** | **`59.9009`** | **`0.5784`** |

Adding raw uncurated calendar integers (`B_base_plus_time`) slightly degraded linear validation MAE relative to `A_base`, while adding historical lags (`C`), shifted rolling statistics (`D`), and domain/interaction features (`E`) progressively improved RMSE and R². Removing exact random noise duplicates (`rv1`, `rv2`) and redundant raw calendar counters (`minute`, `seconds_since_midnight`, `day_of_month`, `week_of_year`) to obtain the **35-feature set (`F_selected_final`)** achieved the lowest validation MAE (`26.6897` Wh), lowest RMSE (`59.9009` Wh), and highest R² (`0.5784`) with fewer than half the candidate columns.

Visualization: [feature_ablation_validation.png](file:///D:/ApplianceEnergy-DeepLearning/figures/features/feature_ablation_validation.png)

## 11. Leakage Prevention

- All target lags use `shift(k)` (`k >= 1`) referencing only timestamps prior to `t`.
- All rolling features use `shift(1).rolling(window)` excluding timestamp `t`.
- Split targets (`target_Appliances_t_plus_10m`) remain untouched from preprocessing; validation and test features access only permissible historical `Appliances` observations.
- Correlation rankings, Random Forest feature importances, and ablation scalers are fitted strictly on training data.
- The test split remained completely untouched during feature selection and ablation.

## 12. Final Feature Set

**35 selected features:**

`Appliances`, `lights`, `is_weekend`, `hour_sin`, `hour_cos`, `day_of_week_sin`, `day_of_week_cos`, `Appliances_lag_1`, `Appliances_lag_3`, `Appliances_lag_6`, `Appliances_lag_144`, `Appliances_rolling_mean_6`, `Appliances_rolling_std_6`, `Appliances_rolling_mean_18`, `Appliances_rolling_std_18`, `Appliances_lag_12`, `Press_mm_hg`, `Appliances_lag_1008`, `RH_out`, `T3`, `Appliances_lag_18`, `T6_minus_T_out`, `Visibility`, `T4`, `Windspeed`, `RH_2`, `T9_x_RH9`, `RH_5`, `T8`, `T3_x_RH3`, `RH_6`, `RH_3`, `T2`, `T7_x_RH7`, `T1`.

**Excluded noise / redundant raw calendar columns (6):** `rv1`, `rv2`, `minute`, `seconds_since_midnight`, `day_of_month`, `week_of_year`.

Exported datasets under `data/processed/` retain `date`, the `35` selected features, and `target_Appliances_t_plus_10m` (`37` columns total) in original physical units:

- `train_features.csv`: `12,805 × 37`
- `validation_features.csv`: `2,959 × 37`
- `test_features.csv`: `2,960 × 37`

## 13. Validation Results

| Check | Status |
| :--- | :--- |
| Chronological order preserved | **PASS** |
| Timestamps unique | **PASS** |
| No split overlap | **PASS** |
| No future target leakage | **PASS** |
| No future rolling leakage | **PASS** |
| Exact lag alignment verified (`lag_1`, `lag_6`, `lag_144`, `lag_1008`) | **PASS** |
| Zero NaNs in selected features and target | **PASS** |
| Raw dataset unchanged (`11,979,363` bytes, SHA-256 verified) | **PASS** |
| **Overall Status** | **PASS** |

## 14. Conclusion

The leakage-safe feature-engineering pipeline expanded the `28` base numeric columns to `72` candidate features covering calendar/cyclical time, historical target lags, shifted rolling statistics, temperature–humidity interactions, and indoor–outdoor temperature differences. Training-only selection combined with controlled validation ablation identified a parsimonious `35`-feature set that outperformed every larger candidate group on validation MAE (`26.6897` Wh), RMSE (`59.9009` Wh), and R² (`0.5784`). The resulting feature datasets under `data/processed/` are verified and ready for baseline modeling and deep-learning sequence generation.
