# Final Validation-Based Model Selection

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Selection Table:** [final_model_selection.csv](file:///D:/ApplianceEnergy-DeepLearning/experiments/final_model_selection.csv)  
**Test-Set Status:** `LOCKED — NOT LOADED OR EVALUATED`

---

## 1. Objective

Select the final forecasting model candidate using **validation performance only**, prior to unlocking and evaluating the held-out test set. No new models are trained, no hyperparameters are modified, and no test observations are inspected during this selection step.

The `Optimized GRU L=144` candidate evaluated in this report was obtained from the controlled, staged hyperparameter optimization documented in `notebooks/08_gru_optimization.ipynb`. This report performs the subsequent validation-only comparison and selection among all evaluated candidate models.

**Workflow:**

- `08_gru_optimization.ipynb` → controlled/staged GRU hyperparameter optimization
- `09_cnn_lstm.ipynb` → additional CNN-LSTM architecture evaluation
- `10_final_model_selection.ipynb` → validation-only comparison and final candidate selection
- `11_final_test_evaluation.ipynb` → single locked evaluation on the untouched test set

## 2. Relationship to the Optimization Stage

- `08_gru_optimization.ipynb` performed the controlled/staged hyperparameter optimization on the leading GRU `L=144` architecture.
- The optimization evaluated GRU capacity, dropout, and learning rate using the chronological validation split.
- `Optimized GRU L=144` is therefore the output of that optimization stage, not a model invented or retrained during validation-based model selection.
- This report compares that optimized candidate with the previously evaluated Linear Regression, LSTM, GRU, and CNN-LSTM candidates.
- No additional optimization, retraining, or hyperparameter tuning occurs during final model selection.
- The test set remains completely locked throughout this stage.

## 3. Evaluation Protocol

- **Chronological design:** Strict `70% / 15% / 15%` chronological train/validation/test split (`shuffle = False` for all sequence models) using the finalized `35`-feature pipeline and training-only `StandardScaler` artifacts.
- **Test-set lock:** Neither `test_preprocessed.csv`, `test_features.csv`, `test_model_ready.csv`, nor test sequence arrays were loaded or evaluated.
- **Primary selection metric:** **Validation RMSE (Wh)** — chosen because this is a regression forecasting task and RMSE penalizes larger prediction errors (such as appliance demand spikes) more heavily than MAE.
- **Supporting metrics:**
  - **MAE (Wh):** Secondary absolute-error metric.
  - **R²:** Secondary explanatory-performance metric.
  - **MAPE (%):** Contextual metric only, because the target contains relatively low baseline values that amplify percentage errors.
- No composite score is invented, and no model is claimed to be universally best across every dataset or horizon.

## 4. Validation Leaderboard

All values are read verbatim from existing experiment logs (`baseline_results.csv`, `lstm_results.csv`, `gru_results.csv`, `gru_optimization_results.csv`, and `cnn_lstm_results.csv`) and ranked by **validation RMSE** (lower is better):

| Rank | Model | MAE (Wh) | RMSE (Wh) | R² | MAPE (%) | Selected |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **1** | **Optimized GRU L=144** | **`26.4946`** | **`57.5064`** | **`0.5878`** | `26.7165` | **Yes** |
| 2 | GRU L=144 | `27.5305` | `58.0475` | `0.5800` | `28.4792` | No |
| 3 | CNN-LSTM L=144 | `27.4860` | `59.5898` | `0.5574` | `26.9361` | No |
| 4 | Linear Regression | `26.6897` | `59.9009` | `0.5784` | **`25.8207`** | No |
| 5 | LSTM L=72 | `29.4597` | `62.1248` | `0.5304` | `29.4449` | No |

## 5. Model Selection

Selected final model candidate: **`Optimized GRU L=144`** (`models/gru_optimized_best.keras`, `32` GRU units, `dropout = 0.20`, `Dense(32, relu)`, `Dense(1)`, `Adam(lr=0.001)`, `batch_size = 64`, `L = 144`).

Under the validation protocol, `Optimized GRU L=144` achieves:

- **Lowest validation RMSE:** `57.5064 Wh`
- **Lowest validation MAE:** `26.4946 Wh`
- **Highest validation R²:** `0.5878`

Linear Regression achieves a lower contextual `MAPE` (`25.8207%` vs `26.7165%`), but `MAPE` does not determine final selection because it is sensitive to low baseline energy readings and is not the primary regression metric.

## 6. Comparison With Linear Regression

Measured validation differences (`Optimized GRU L=144` vs `Linear Regression`):

- **RMSE improvement:** `59.9009 - 57.5064 = 2.3945 Wh` lower
- **MAE improvement:** `26.6897 - 26.4946 = 0.1951 Wh` lower
- **R² improvement:** `0.5878 - 0.5784 = 0.0094` higher
- **MAPE difference:** `26.7165 - 25.8207 = 0.8958` percentage points higher

These differences show a modest, consistent advantage for `Optimized GRU L=144` on the primary squared-error metric (`RMSE`), a slight edge on `MAE` and `R²`, and slightly higher relative percentage error (`MAPE`) compared with the linear baseline.

## 7. Comparison With Other Deep-Learning Models

- **LSTM L=72 (`RMSE = 62.1248 Wh`, `MAE = 29.4597 Wh`, `R² = 0.5304`):** Ranked lowest among the five compared models on validation RMSE, MAE, and R².
- **GRU L=144 (`RMSE = 58.0475 Wh`, `MAE = 27.5305 Wh`, `R² = 0.5800`):** Strongest unoptimized deep-learning model, outperforming LSTM L=72 (`-4.0773 Wh` RMSE) and Linear Regression (`-1.8534 Wh` RMSE).
- **Optimized GRU L=144 (`RMSE = 57.5064 Wh`, `MAE = 26.4946 Wh`, `R² = 0.5878`):** Further reduced validation RMSE by `0.5411 Wh` and MAE by `1.0359 Wh` relative to GRU L=144 using a smaller `32`-unit recurrent layer.
- **CNN-LSTM L=144 (`RMSE = 59.5898 Wh`, `MAE = 27.4860 Wh`, `R² = 0.5574`):** Evaluated as an additional hybrid architecture. It improved substantially over standalone LSTM L=72 (`-2.5350 Wh` RMSE) and edged below Linear Regression on RMSE (`-0.3111 Wh`), but did **not** outperform either GRU configuration (`+2.0834 Wh` worse RMSE than Optimized GRU L=144).

## 8. Limitations

- Model selection is based on a single chronological validation window (`2016-04-16 15:20:00` to `2016-05-07 04:20:00`).
- Validation performance differences among the top candidates (Optimized GRU, GRU, CNN-LSTM, and Linear Regression) are relatively modest.
- Generalization performance on unseen future data remains unknown until the held-out test set is evaluated once.
- The test set has not yet been evaluated.

## 9. Final Decision

`Optimized GRU L=144` is designated as the **selected final model candidate** based strictly on validation performance (`RMSE = 57.5064 Wh`, `MAE = 26.4946 Wh`, `R² = 0.5878`). This designation was made before any test-set access. It is not claimed to be the best model on unseen test data until the single locked test evaluation is completed.

**Next step:** Perform the single, locked evaluation of `Optimized GRU L=144` on the untouched test set, with the frozen selected model and frozen preprocessing artifacts. Reference baseline metrics may be reported for context, but the selected model must not be changed based on the test results.
