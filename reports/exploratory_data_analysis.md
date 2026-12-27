# Appliance Energy Prediction — Exploratory Data Analysis

**Author:** Nithushan Uthayarasa  
**Project:** Appliance Energy Prediction Using Deep Learning  
**Notebook:** [01_eda.ipynb](file:///D:/ApplianceEnergy-DeepLearning/notebooks/01_eda.ipynb)  
**Source Data:** [energy_data_set.csv](file:///D:/ApplianceEnergy-DeepLearning/data/raw/energy_data_set.csv) (read-only)  
**Analysis Date:** 2026-12-27

---

## 1. Executive Summary

This report documents the exploratory data analysis (EDA) of a residential multivariate energy consumption time series spanning approximately 4.5 months at 10-minute intervals (`19,735` observations across `29` variables). The dataset is complete and temporally contiguous, with zero missing values, zero duplicate rows, zero duplicate timestamps, and no sampling gaps.

The target variable (`Appliances`, measured in Wh) is strongly right-skewed with pronounced daily seasonality and strong short-term autocorrelation (`lag_1 = 0.7532`). Individual contemporaneous linear correlations with predictor variables are modest, and substantial multicollinearity exists among indoor/outdoor temperature and humidity sensors as well as two identically equal random variables (`rv1`, `rv2`). These findings indicate that historical target information, cyclical temporal features, nonlinear relationships, and sequence-based models are appropriate candidates for subsequent modeling experiments.

---

## 2. Dataset Overview

| Property | Value |
| :--- | :--- |
| **Source file** | `data/raw/energy_data_set.csv` |
| **File size** | `11,979,363` bytes |
| **SHA-256 checksum** | `2820BF712AD0275CB18B85A05250926100D8E65EBB9F4D2D016CA91EA152A25D` |
| **Dimensions** | `19,735` rows × `29` columns |
| **Deep memory usage** | `5.50 MB` |
| **Timestamp column** | `date` (`str` in CSV, parsed in memory to `datetime64`) |
| **Target column** | `Appliances` (`int64`, Wh) |
| **Numeric variables** | `28` |
| **Categorical variables** | `0` |

### Variable Groups

- **Target:** `Appliances` (`int64`, Wh)
- **Lighting:** `lights` (`int64`, Wh; 8 discrete levels from 0 to 70 in steps of 10)
- **Indoor temperatures (°C):** `T1`–`T9` (`float64`)
- **Indoor relative humidities (%):** `RH_1`–`RH_9` (`float64`)
- **Outdoor / weather variables:** `T_out` (°C), `Press_mm_hg` (mm Hg), `RH_out` (%), `Windspeed` (m/s), `Visibility` (km), `Tdewpoint` (°C) (`float64`)
- **Auxiliary random variables:** `rv1`, `rv2` (`float64`)

### Schema Observation

Fields referenced in some generic descriptions of the Appliances Energy Prediction benchmark—specifically capitalized `Date` and `Lights`, as well as `NSM`, `WeekStatus`, and `Day_of_week`—are **not** present in this CSV file. All analysis reflects the actual observed schema.

---

## 3. Data Quality Assessment

| Check | Result |
| :--- | ---: |
| **Total missing cells** | `0` (`0.0%` across all 29 columns) |
| **Columns with missing values** | `0` |
| **Complete duplicate rows** | `0` |
| **Duplicate timestamps (`date`)** | `0` |
| **Duplicate measurement rows (excl. `date`)** | `0` |
| **Unparsed timestamps** | `0` |

The raw data requires no imputation or deduplication. Any future feature-engineering pipeline that introduces lagged or rolling variables should still handle boundary `NaN` values defensively.

---

## 4. Temporal Structure

| Metric | Value |
| :--- | :--- |
| **First timestamp** | `2016-01-11 17:00:00` |
| **Last timestamp** | `2016-05-27 18:00:00` |
| **Total elapsed duration** | `137 days 01:00:00` |
| **Observed rows** | `19,735` |
| **Consecutive intervals** | `19,734` |
| **Sampling frequency** | `10 minutes` (exact across all intervals) |
| **Already sorted ascending** | `True` |
| **Non-10-minute intervals (gaps)** | `0` |
| **Expected rows on continuous 10-min grid** | `19,735` (difference: `0`) |

The series forms an uninterrupted, evenly spaced 10-minute grid, which simplifies lag definitions, rolling windows, and fixed-length sequence construction.

---

## 5. Target Variable Analysis

Summary statistics for `Appliances` (Wh):

| Statistic | Value |
| :--- | ---: |
| Count | `19,735` |
| Mean | `97.69` |
| Median (p50) | `60.00` |
| Std Dev | `102.52` |
| Minimum | `10.00` |
| Maximum | `1,080.00` |
| IQR (p75 − p25) | `50.00` (`50.00` to `100.00`) |
| Skewness | `3.386` |
| Excess kurtosis | `13.668` |
| Zero values | `0` |
| Unique values | `92` |
| p01 / p05 / p10 | `20.00` / `30.00` / `40.00` |
| p90 / p95 / p99 | `196.00` / `330.00` / `576.60` |

The distribution is strongly right-skewed: most observations cluster near the low baseline (`50–100` Wh), with occasional sharp demand spikes extending to `1,080` Wh. Because there are no zero values but many low-magnitude readings, percentage-based metrics such as MAPE are sensitive to small denominators; absolute and squared error metrics in original Wh units (`MAE` and `RMSE`) provide more reliable primary evaluation criteria.

Figures:
- [target_distribution.png](file:///D:/ApplianceEnergy-DeepLearning/figures/eda/target_distribution.png)
- [target_boxplot.png](file:///D:/ApplianceEnergy-DeepLearning/figures/eda/target_boxplot.png)
- [target_over_time.png](file:///D:/ApplianceEnergy-DeepLearning/figures/eda/target_over_time.png)

---

## 6. Seasonal Patterns

Temporary calendar attributes derived from `date` in memory reveal the following temporal patterns:

- **Daily (hourly) seasonality:** Pronounced diurnal cycle. Overnight consumption (`00:00–05:00`) is low and steady (`48.24–52.79` Wh mean, `50.0` Wh median). Demand rises beginning around `07:00` (`78.65` Wh), reaches a midday plateau between `10:00` and `13:00` (`123.64–133.13` Wh), moderates slightly at `14:00–15:00` (`105.83–108.28` Wh), and peaks in the early evening at **`18:00`** (`190.36` Wh mean, `120.0` Wh median, `158.04` Wh std).
- **Weekly variation:** Modest overall difference between weekdays (`mean = 96.59` Wh, `median = 60.0` Wh, `n = 14,263`) and weekends (`mean = 100.58` Wh, `median = 70.0` Wh, `n = 5,472`). Across individual days, mean consumption ranges from `87.12` Wh (Tuesday) to `111.45` Wh (Monday).
- **Monthly behavior:** Averages are relatively stable across the observed period (`2016-01`: `97.03` Wh, `2016-02`: `100.95` Wh, `2016-03`: `96.95` Wh, `2016-04`: `98.89` Wh, `2016-05`: `94.20` Wh). Note that January starts on January 11 and May ends on May 27.

Figures:
- [hourly_appliances_pattern.png](file:///D:/ApplianceEnergy-DeepLearning/figures/eda/hourly_appliances_pattern.png)
- [weekly_appliances_pattern.png](file:///D:/ApplianceEnergy-DeepLearning/figures/eda/weekly_appliances_pattern.png)

---

## 7. Correlation Analysis

Pearson correlation coefficients (`r`) with `Appliances` (sorted by magnitude):

| Feature | Pearson `r` |
| :--- | ---: |
| `lights` | `0.1973` |
| `RH_out` | `-0.1523` |
| `T2` | `0.1201` |
| `T6` | `0.1176` |
| `T_out` | `0.0992` |
| `RH_8` | `-0.0940` |
| `Windspeed` | `0.0871` |
| `RH_1` | `0.0860` |
| `T3` | `0.0851` |
| `RH_6` | `-0.0832` |

Weakest linear associations include `Visibility` (`0.0002`), `RH_5` (`0.0070`), `T9` (`0.0100`), `rv1` (`-0.0111`), and `rv2` (`-0.0111`).

**Interpretation note:** Low contemporaneous Pearson correlation does not imply a variable has no predictive value. Appliance demand may depend on nonlinear responses, interactions between indoor and outdoor environmental conditions, daily occupancy cycles, and lagged temporal history. Correlation is therefore treated as an exploratory diagnostic rather than a final feature-selection criterion.

Figure: [correlation_heatmap.png](file:///D:/ApplianceEnergy-DeepLearning/figures/eda/correlation_heatmap.png)

---

## 8. Autocorrelation Analysis

Sample autocorrelation (ACF) of `Appliances` at key domain horizons:

| Lag (steps) | Horizon | ACF |
| ---: | :--- | ---: |
| `1` | 10 min | `0.7532` |
| `3` | 30 min | `0.4378` |
| `6` | 1 hour | `0.3237` |
| `12` | 2 hours | `0.3109` |
| `18` | 3 hours | `0.1706` |
| `36` | 6 hours | `0.0206` |
| `72` | 12 hours | `-0.1009` |
| `144` | 24 hours | `0.2167` |
| `288` | 48 hours | `0.1632` |
| `1008` | 7 days | `0.2220` |

Strong short-term persistence (`lag_1 = 0.7532`, `lag_3 = 0.4378`, `lag_6 = 0.3237`) indicates that recent consumption values carry substantial temporal information. After decaying to a negative trough around 12 hours (`-0.1009`), autocorrelation rebounds clearly at 24 hours (`0.2167`) and 7 days (`0.2220`), consistent with recurring daily and weekly household routines.

Figure: [acf_appliances.png](file:///D:/ApplianceEnergy-DeepLearning/figures/eda/acf_appliances.png)

---

## 9. Outlier Assessment

A conventional IQR diagnostic (`Q1 − 1.5 × IQR`, `Q3 + 1.5 × IQR`) was computed strictly as an initial screening tool. Importantly, a **statistical outlier** is not equivalent to an **invalid or corrupted observation**.

- **`Appliances`:** `2,138` observations (`10.83%`) exceed the upper fence of `175.00` Wh (maximum `1,080` Wh; `0` below the lower fence). The highest readings occur mainly during active afternoon and evening periods (e.g., `2016-01-16 18:50:00` at `1,080` Wh and `2016-01-21 18:50:00` at `1,070` Wh), consistent with legitimate high-power household appliances. Because the forecasting objective is to predict real energy demand—including peak periods—these observations are **retained**.
- **`lights`:** This variable is heavily zero-inflated (`77.284%` zeros), yielding `Q1 = 0`, `Q3 = 0`, and `IQR = 0`. Consequently, the conventional IQR fence collapses to `0` and flags every non-zero lighting reading as an outlier. That rule is **unsuitable** for interpreting `lights`; non-zero values represent valid lighting-on periods rather than sensor errors, and no rows are removed.
- **Environmental variables:** Weather and indoor readings fall within physically plausible ranges for the winter–spring observation period (`T_out`: `-5.0` to `26.1 °C`; `RH_out`: `24.0%` to `100.0%`; `Press_mm_hg`: `729.3` to `772.3` mm Hg; `Windspeed`: `0.0` to `14.0` m/s).

---

## 10. Feature Redundancy

- **Exact duplicate features:** `rv1` and `rv2` are identically equal across all `19,735` observations (`max |rv1 - rv2| = 0.0`, `r = 1.0000`). Both also exhibit near-zero linear correlation with `Appliances` (`-0.0111`). No variable is removed during EDA; elimination should be evaluated through validation-based feature selection and ablation experiments.
- **Multicollinearity:** `23` predictor pairs exceed `|r| >= 0.85` (including `rv1`–`rv2`). Leading sensor pairs include `T6`–`T_out` (`0.9748`), `T7`–`T9` (`0.9448`), `T5`–`T9` (`0.9111`), `T3`–`T9` (`0.9013`), and `RH_3`–`RH_4` (`0.8990`). High collinearity reflects shared building thermal and weather states; its impact differs across model families (generally more consequential for ordinary linear regression than for tree ensembles or neural networks).

---

## 11. Key Findings

1. The dataset is complete and regular: `19,735` rows × `29` columns, exact 10-minute intervals over `137 days 01:00:00`, zero missing values, zero duplicates, and zero timestamp gaps.
2. `Appliances` is strongly right-skewed (`mean = 97.69` Wh, `median = 60.00` Wh, `skewness = 3.386`, range `10–1,080` Wh) with zero exact-zero readings.
3. Consumption exhibits strong daily seasonality peaking near `18:00` (`190.36` Wh mean), modest weekday/weekend variation (`96.59` vs `100.58` Wh mean), and stable monthly averages.
4. Individual linear correlations with `Appliances` are modest, while `rv1` and `rv2` are exact duplicates and `22` additional sensor pairs exceed `|r| = 0.85`.
5. `Appliances` shows strong short-term autocorrelation (`lag_1 = 0.7532`) and meaningful daily (`lag_144 = 0.2167`) and weekly (`lag_1008 = 0.2220`) rebounds.
6. Conventional IQR outlier screening is unsuitable for zero-inflated `lights` (`IQR = 0`); upper-fence `Appliances` spikes appear physically plausible and are retained.

---

## 12. Implications for Predictive Modeling

The exploratory findings support further investigation of the following modeling practices and candidate features (none implemented yet):

- **Chronological evaluation:** Preserve temporal ordering via a chronological train/validation/test split; fit all data-dependent transformations (such as scalers) strictly on the training split.
- **Baseline benchmarking:** Strong `lag_1` persistence (`0.7532`) supports benchmarking against a naive persistence forecast (`y(t) = y(t − 1)`) alongside linear and nonlinear tabular baselines.
- **Candidate engineered features:**
  - Time-based and cyclical encodings derived from `date` (`hour`, `day_of_week`, weekend indicator, sine/cosine transforms).
  - Strictly historical lagged target values (e.g., `1, 3, 6, 12, 18, 36, 72, 144` steps, and optionally `1008`).
  - Shifted rolling statistics (e.g., 1-hour and 3-hour mean/std computed exclusively from prior observations).
  - Domain-informed environmental features (e.g., indoor–outdoor temperature differences and temperature–humidity interactions).
- **Candidate model families:** Compare classical linear and nonlinear tree-based regressors with sequence-based recurrent neural networks (LSTM and GRU) using candidate window lengths such as `36` (6 h), `72` (12 h), and `144` (24 h). No model family is presumed superior prior to empirical validation.
- **Feature selection:** Evaluate redundant and auxiliary columns (including `rv1`, `rv2`, and strongly collinear sensors) using evidence-based validation and ablation rather than correlation thresholds alone.
- **Primary metrics:** Report `MAE` and `RMSE` in original Wh units alongside `R²`, interpreting `MAPE` cautiously due to low-consumption baseline periods.

---

## 13. Reproducibility Information

| Item | Value |
| :--- | :--- |
| **Python** | `3.12.10` |
| **pandas** | `3.1.2` |
| **NumPy** | `2.5.5` |
| **Matplotlib** | `3.11.2` |
| **Seaborn** | `0.13.2` |
| **Random seed** | `42` |
| **Jupyter kernel** | `appliance-energy-ml` (`Python (Appliance Energy ML)`) |
| **Raw dataset path** | `data/raw/energy_data_set.csv` |
| **Raw dataset SHA-256** | `2820BF712AD0275CB18B85A05250926100D8E65EBB9F4D2D016CA91EA152A25D` |
| **Notebook** | `notebooks/01_eda.ipynb` (executed cleanly from a fresh kernel with zero stderr/warning outputs) |

### Limitations

- Data covers approximately 4.5 months (January–May 2016) from a single residence; full annual seasonality (summer cooling and autumn transitions) is not observed.
- Exploratory correlations capture only linear contemporaneous relationships.
- No predictive model performance, feature importance, or ablation results are reported here.
