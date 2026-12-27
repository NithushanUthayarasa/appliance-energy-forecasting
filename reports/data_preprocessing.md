# Data Preprocessing

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Module:** [preprocessing.py](file:///D:/ApplianceEnergy-DeepLearning/src/preprocessing.py)  
**Notebook:** [02_preprocessing.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/02_preprocessing.ipynb)  
**Source Data:** [energy_data_set.csv](file:///D:/ApplianceEnergy-DeepLearning/data/raw/energy_data_set.csv) (read-only)  
**Metadata:** [preprocessing_metadata.json](file:///D:/ApplianceEnergy-DeepLearning/data/processed/preprocessing_metadata.json)

---

## 1. Objective

Establish a reproducible, leakage-safe preprocessing and temporal splitting foundation for one-step-ahead residential appliance energy forecasting (`t + 10 minutes`). No feature engineering (calendar transforms, lags, rolling statistics, or interaction terms), imputation, outlier removal, or model training is performed in this workflow.

## 2. Source Dataset

| Property | Value |
| :--- | :--- |
| **Filename** | `energy_data_set.csv` |
| **File size** | `11,979,363` bytes |
| **SHA-256 checksum** | `2820BF712AD0275CB18B85A05250926100D8E65EBB9F4D2D016CA91EA152A25D` |
| **Rows** | `19,735` |
| **Columns** | `29` |
| **Raw schema** | `date`, `Appliances`, `lights`, `T1`–`T9`, `RH_1`–`RH_9`, `T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`, `rv1`, `rv2` |

The raw CSV is treated as strictly read-only; its size and SHA-256 digest are verified both before and after processing.

## 3. Timestamp Validation

The `date` column was parsed to datetime and validated against a continuous 10-minute grid:

| Check | Result |
| :--- | :--- |
| **Unparsed timestamps** | `0` |
| **Duplicate timestamps** | `0` |
| **Already sorted chronologically** | `True` |
| **First timestamp** | `2016-01-11 17:00:00` |
| **Last timestamp** | `2016-05-27 18:00:00` |
| **Minimum interval** | `0 days 00:10:00` |
| **Maximum interval** | `0 days 00:10:00` |
| **Most common interval** | `0 days 00:10:00` |
| **Unexpected intervals (gaps)** | `0` |
| **Missing grid timestamps** | `0` |

## 4. Data Quality Assessment

| Check | Result |
| :--- | ---: |
| **Total missing values** | `0` |
| **Duplicate rows** | `0` |
| **Duplicate timestamps** | `0` |
| **Infinite numeric values** | `0` |
| **Missing target source values (`Appliances`)** | `0` |

## 5. Missing-Value Handling

No missing-value imputation was required because the raw dataset contains no missing observations. No mean, median, interpolation, forward-fill, or backward-fill operations were applied.

## 6. Outlier Treatment

Statistical outlier detection was performed during EDA. High appliance-consumption observations were retained because they may represent genuine energy-use events rather than erroneous measurements. Removing these observations could artificially reduce the difficulty of the forecasting problem and bias model evaluation.

## 7. Forecasting Target Definition

The forecasting objective is to predict appliance energy consumption **10 minutes into the future**:

```text
target_Appliances_t_plus_10m(t) = Appliances(t + 10 minutes)
```

Instead of shifting `Appliances` globally across the entire dataset prior to splitting, the dataset is split chronologically first and the target shift (`shift(-1)`) is applied independently inside each split. The final feature row of each split is dropped because its next timestamp lies outside that split.

## 8. Chronological Dataset Split

A chronological `70/15/15` train-validation-test split was selected to preserve temporal ordering while providing a dedicated validation period for model and hyperparameter selection. The test period remains untouched until final evaluation. No shuffling or random sampling was applied.

| Split | Rows Before Target | Rows After Target | Share (%) | Start Timestamp | End Timestamp (after target drop) | Raw Split End Timestamp |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **Train** | `13,814` | `13,813` | `70.00` | `2016-01-11 17:00:00` | `2016-04-16 15:00:00` | `2016-04-16 15:10:00` |
| **Validation** | `2,960` | `2,959` | `15.00` | `2016-04-16 15:20:00` | `2016-05-07 04:20:00` | `2016-05-07 04:30:00` |
| **Test** | `2,961` | `2,960` | `15.00` | `2016-05-07 04:40:00` | `2016-05-27 17:50:00` | `2016-05-27 18:00:00` |

Strict temporal separation holds both before and after target construction:

```text
2016-04-16 15:00:00 < 2016-04-16 15:20:00   (max train < min validation)
2016-05-07 04:20:00 < 2016-05-07 04:40:00   (max validation < min test)
```

> **Boundary timestamp note:** There is no missing 10-minute observation between splits. The apparent 20-minute interval between the retained end timestamp of a split and the start timestamp of the next split occurs because the final raw feature row (`2016-04-16 15:10:00` in train and `2016-05-07 04:30:00` in validation) is removed after independent target construction.

## 9. Scaling Strategy

Separate `StandardScaler` instances were fitted **exclusively on the training split** (`13,813` rows, `2016-01-11 17:00:00` to `2016-04-16 15:00:00`):

- **`feature_scaler.joblib`:** Fits all `28` numeric feature columns (`Appliances`, `lights`, `T1`–`T9`, `RH_1`–`RH_9`, `T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`, `rv1`, `rv2`). Timestamps (`date`) are never scaled.
- **`target_scaler.joblib`:** Fits `target_Appliances_t_plus_10m` separately so deep learning models can optionally train on standardized targets and inverse-transform predictions back into Wh.

The processed CSV files are **not** stored as scaled model matrices; they remain in original physical units so downstream feature engineering can compute lag, rolling, and interaction features cleanly without double-scaling. The fitted scalers are saved separately for downstream modeling, and validation/test data are transformed solely using the training-fitted scalers.

## 10. Leakage Prevention

1. **No random splitting or shuffling:** Chronological order is preserved strictly.
2. **Independent target construction per split:** Target construction is performed independently within each chronological split. For every retained feature timestamp `t`, the target is the `Appliances` value at the next 10-minute timestamp within the same split. The final feature row of each split is removed because its next timestamp belongs outside that split. Therefore, no training target references validation data and no validation target references test data.
3. **Training-only scaler fitting:** Both scalers record `n_samples_seen_ == 13813` (training rows only), and their learned means match the training split statistics.
4. **Target inverse transformation verified:** `target_scaler.inverse_transform` recovers validation targets in Wh within `1e-9`.

## 11. Processed Dataset Outputs

Saved under `data/processed/` (ignored by Git except `.gitkeep`):

| Artifact | Purpose | Size (bytes) |
| :--- | :--- | ---: |
| `train_preprocessed.csv` | Unscaled training split (`13,813 × 30`) | `3,995,685` |
| `validation_preprocessed.csv` | Unscaled validation split (`2,959 × 30`) | `839,408` |
| `test_preprocessed.csv` | Unscaled test split (`2,960 × 30`) | `864,391` |
| `feature_scaler.joblib` | Training-fitted feature `StandardScaler` | `1,720` |
| `target_scaler.joblib` | Training-fitted target `StandardScaler` | `864` |
| `preprocessing_metadata.json` | Machine-readable provenance and validation metadata | `2,735` |

## 12. Validation Results

| Validation Check | Status |
| :--- | :--- |
| Raw dataset size & SHA-256 unchanged | **PASS** (`11,979,363` bytes) |
| Timestamp continuity (10-min frequency, 0 gaps, 0 duplicates) | **PASS** |
| Chronological non-overlapping splits (`train < validation < test`) | **PASS** |
| Target boundary leakage free | **PASS** |
| Zero unexpected NaNs (raw, unscaled, scaled) | **PASS** |
| Scalers fitted strictly on training split | **PASS** |
| Target inverse transformation verified | **PASS** |
| Exported CSVs and scalers reload cleanly | **PASS** |
| **Overall Status** | **PASS** |

## 13. Conclusion

The dataset has been validated, split chronologically without overlap or boundary leakage, and prepared with training-only `StandardScaler` artifacts and complete metadata. The resulting splits under `data/processed/` are ready to support subsequent feature engineering, baseline modeling, and deep-learning sequence generation.
