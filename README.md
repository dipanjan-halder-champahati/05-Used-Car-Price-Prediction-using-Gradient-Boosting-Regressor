# Used Car Price Prediction using Gradient Boosting Regressor

An end-to-end, leak-free Machine Learning regression project predicting the fair market `selling_price` (in INR ₹) of used cars in India using a **Gradient Boosting Regressor**, benchmarked against **Random Forest Regressor** and baseline algorithms.

## Project Overview & Objectives

Because the Indian used car market is fragmented and decentralized, vehicle prices vary sharply by brand, model, age, mileage, engine capacity, power output, fuel type, and transmission. This project builds a reproducible, beginner-friendly Data Science pipeline to:

1. Profile the CarDekho dataset and surface data quality anomalies (`seats == 0`, exact duplicates, extreme odometer readings, luxury outliers).
2. Perform visual Exploratory Data Analysis (EDA) across target, categorical, numerical, and bivariate relationships.
3. Implement strictly leak-free preprocessing using scikit-learn's `Pipeline`, `ColumnTransformer`, and cross-fitted `TargetEncoder`.
4. Benchmark `GradientBoostingRegressor` against `RandomForestRegressor`, `DecisionTreeRegressor`, `KNeighborsRegressor`, `Ridge`, `Lasso`, and `LinearRegression`.
5. Tune `GradientBoostingRegressor` hyperparameters via 5-fold `RandomizedSearchCV` and diagnose convergence using staged RMSE curves and residual plots.
6. Explain predictions using impurity-based feature importances and **SHAP (`TreeExplainer`)** plots.
7. Provide an in-memory reusable `predict_car_price()` inference function supporting unit-formatted strings (`kmpl`, `cc`, `bhp`) and unseen brand/model categories.

## Repository Structure

```text
05Used Car Price Prediction using Gradient Boosting Regressor/
├── dataset/
│   └── original_dataset.csv
├── used_car_price_prediction.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

All visualizations are rendered inline with `%matplotlib inline` and `plt.show()`, and all outputs and charts (`17` embedded PNG plots) are saved directly inside `used_car_price_prediction.ipynb` so they remain visible on GitHub without rerunning the code.

## Dataset Description

`dataset/original_dataset.csv` combines the two uploaded CarDekho imputed CSV parts (`7,706` + `7,705` rows, zero ID overlap, byte-for-byte verified) into **15,411 rows × 14 columns** with **0 missing values** and pre-parsed numeric mechanical columns.

| Feature | Description | Unique / Range |
| --- | --- | --- |
| `Unnamed: 0` | Original row identifier (dropped before modeling) | `0`–`19,543` |
| `car_name` | Full car name (`brand` + `model`, dropped as redundant) | `121` unique |
| `brand` | Manufacturer brand name | `32` unique (top: `Maruti`, `4,992`) |
| `model` | Specific vehicle model | `120` unique (top: `i20`, `906`) |
| `seller_type` | Seller category | `3` (`Dealer`, `Individual`, `Trustmark Dealer`) |
| `fuel_type` | Fuel category | `5` (`Petrol`, `Diesel`, `CNG`, `LPG`, `Electric`) |
| `transmission_type` | Transmission type | `2` (`Manual`, `Automatic`) |
| `vehicle_age` | Years since original purchase | `0`–`29` yrs (mean `6.04`) |
| `km_driven` | Odometer reading | `100`–`3,800,000` km (median `50,000`) |
| `mileage` | Fuel efficiency (kmpl) | `4.00`–`33.54` (mean `19.70`) |
| `engine` | Engine displacement (cc) | `793`–`6,592` (mean `1,486.06`) |
| `max_power` | Maximum engine power (BHP) | `38.40`–`626.00` (mean `100.59`) |
| `seats` | Seating capacity | `0`–`9` (median `5`) |
| `selling_price` | Target listing price (INR ₹) | ₹`40,000`–₹`39,500,000` (median ₹`556,000`, skew `10.05`) |

### Verified Data Quality Findings

- **167 exact duplicate rows** (excluding `Unnamed: 0`) removed **before** train-test splitting (`15,411` → `15,244` rows; `12,195` train / `3,049` test).
- **2 rows with `seats == 0`** (`Honda City` and `Nissan Kicks`) flagged as `NaN` and imputed using the training median inside the pipeline.
- **14 listings with `km_driven >= 500,000` km** (max `3,800,000` km on a 5-year-old Mahindra XUV500) and **7 luxury listings >= ₹1 Cr** (max ₹`39,500,000`, 99th percentile ₹`4,545,000`).

## Methodology

1. **Leak-Free Preprocessing (`ColumnTransformer` inside `Pipeline`):**
   - Numerical (`vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`, `seats`): `SimpleImputer(strategy='median')` → `StandardScaler()`.
   - High-cardinality categorical (`brand`, `model`): `SimpleImputer(strategy='most_frequent')` → `TargetEncoder(target_type='continuous', smooth='auto', cv=5, random_state=42)`.
   - Low-cardinality categorical (`seller_type`, `fuel_type`, `transmission_type`): `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)`.
   - Produces **15** transformed features.
2. **Improvements Over the Original Demo Notebook:**
   - Replaced hardcoded `'cardekho_imputated.csv'` with relative `'dataset/original_dataset.csv'`.
   - Fixed copy-paste Random Forest references, typo `"Graident BoostRegressor"`, and `"Top 20"`/`top_30` plot comment mismatches.
   - Eliminated manual full-train target encoding leakage and standalone scaling.
   - Removed 167 duplicates pre-split and replaced `seats == 0` with `NaN` for median imputation.
   - Added `RandomForestRegressor` benchmark, staged boosting RMSE curve, residual diagnostics, and weak-learner tree visualization (`estimators_[0, 0]`).
   - Replaced hardcoded tuned parameters with `random_search.best_estimator_` and removed all `.pkl`/`.joblib` file exports.
   - Used pandas 3.x-safe `select_dtypes(exclude='number').describe().T` (zero stderr warnings).

## Actual Results

### Baseline Model Benchmark (80/20 Split: 12,195 Train / 3,049 Test)

| Model | Train RMSE (₹) | Train MAE (₹) | Train R² | Test RMSE (₹) | Test MAE (₹) | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest Regressor | 168,477.22 | 57,061.64 | 0.97 | 234,021.83 | 98,031.08 | 0.91 |
| Gradient Boosting Regressor | 211,592.72 | 100,899.80 | 0.95 | 284,659.66 | 108,816.63 | 0.87 |
| Decision Tree | 146,536.35 | 45,980.61 | 0.97 | 313,594.85 | 124,194.33 | 0.84 |
| K-Neighbors Regressor | 503,233.89 | 137,046.98 | 0.70 | 332,731.48 | 134,815.22 | 0.82 |
| Ridge | 436,254.23 | 227,178.19 | 0.78 | 377,294.41 | 216,191.70 | 0.77 |
| Lasso | 436,290.43 | 227,218.75 | 0.78 | 377,311.80 | 216,210.98 | 0.77 |
| Linear Regression | 436,292.56 | 227,221.33 | 0.78 | 377,313.19 | 216,208.90 | 0.77 |

### Hyperparameter Tuning (`RandomizedSearchCV`, 20 Candidates × 5 Folds = 100 Fits)

- **Best 5-Fold CV R²:** `0.8966`
- **Best Hyperparameters:**
  - `n_estimators`: `400`
  - `learning_rate`: `0.03`
  - `max_depth`: `6`
  - `min_samples_split`: `5`
  - `min_samples_leaf`: `1`
  - `max_features`: `'log2'`
  - `subsample`: `0.8`
  - `loss`: `'squared_error'`
- **Staged Convergence:** Lowest test RMSE occurred at stage `400 / 400` (₹`213,779.85`).

### Final Comparison: Tuned GBR vs. Baselines

| Model | Train RMSE (₹) | Train MAE (₹) | Train R² | Test RMSE (₹) | Test MAE (₹) | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline Gradient Boosting | 211,592.72 | 100,899.80 | 0.95 | 284,659.66 | 108,816.63 | 0.87 |
| Baseline Random Forest | 168,477.22 | 57,061.64 | 0.97 | 234,021.83 | 98,031.08 | 0.91 |
| **Tuned Gradient Boosting (Selected)** | **185,164.60** | **81,664.62** | **0.96** | **213,779.85** | **97,138.74** | **0.92** |

Tuning reduced Gradient Boosting's test RMSE by **₹70,879.81 (−24.9%)** and test MAE by **₹11,677.89 (−10.7%)**, surpassing the untuned Random Forest benchmark on all three test metrics.

### Top Feature Importances (Tuned Gradient Boosting Regressor)

| Feature | Importance | Cumulative % |
| --- | ---: | ---: |
| `max_power` | 0.27 | 26.67% |
| `model` | 0.15 | 41.81% |
| `engine` | 0.14 | 55.55% |
| `brand` | 0.11 | 66.98% |
| `vehicle_age` | 0.10 | 76.75% |
| `mileage` | 0.09 | 86.19% |
| `km_driven` | 0.06 | 92.23% |

SHAP analysis on 300 unseen test vehicles (`Maruti Alto`, 6 yrs, 90,000 km, CNG, Manual waterfall example: actual ₹`216,000` vs. predicted ₹`278,933`) confirms that higher `max_power`, premium `model`/`brand`, and lower `vehicle_age` drive predicted prices upward.

### Sample Inference Predictions (`predict_car_price`)

| Scenario | Car | Age | KM Driven | Fuel / Trans | Predicted Price (INR) |
| --- | --- | ---: | ---: | --- | ---: |
| Budget Hatchback (numeric) | Maruti Swift | 5 | 40,000 | Petrol / Manual | ₹459,301 |
| Mid-Size SUV (unit strings) | Hyundai Creta | 3 | 28,000 | Diesel / Automatic | ₹1,239,721 |
| Luxury Sedan (older) | BMW 5 | 7 | 55,000 | Diesel / Automatic | ₹2,129,168 |
| Unseen Brand/Model Edge Case | Rivian R2 | 2 | 15,000 | Electric / Automatic | ₹14,845,128 |

> **Honest Note on Edge Case:** The `Rivian R2` scenario verifies that the pipeline handles unseen brands/models gracefully without crashing. However, because the dataset contains only **4 Electric cars** and treats `engine=0` / `mileage=0` as out-of-distribution, the extrapolated EV estimate (₹`1.48 Cr`) should not be interpreted as a realistic valuation without dedicated EV training data.

## Installation & Execution

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Install dependencies:
pip install -r requirements.txt
# Run Jupyter Notebook:
jupyter notebook used_car_price_prediction.ipynb
```

### Environment Note
This notebook was executed end-to-end on Python `3.12.10` using kernel `used-car-rf-venv` (`Python 3.12 (used-car-rf)`) with `pandas==3.1.2`, `numpy==2.5.5`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `scikit-learn==1.6.1`, and `shap==0.54.1`. `scikit-learn` is pinned below `1.10.0` in `requirements.txt` for compatibility on this Windows machine (where Windows Application Control blocked `.pyd` binaries in `1.10.0`), and execution was performed via `nbclient` (`31/31` code cells succeeded, `0` errors, `0` stderr messages, `17` embedded PNGs).

## Conclusion

With leak-free cross-fitted target encoding and systematic hyperparameter tuning, the **Gradient Boosting Regressor** achieves **Test R² = 0.92**, **Test RMSE = ₹213,779.85**, and **Test MAE = ₹97,138.74** — outperforming both the default Gradient Boosting baseline and Random Forest baseline. Key pricing drivers align closely with automotive domain knowledge (`max_power`, `model`, `engine`, `brand`, and `vehicle_age`). Future improvements could collect vehicle condition, ownership count, and city/region features, model `log1p(selling_price)` to stabilize luxury-tier variance, and add substantial Electric Vehicle listings.
