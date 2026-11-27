# Presentation Deck: Machine Learning House Price Prediction
### *5-Minute Technical Presentation for Module 3 Assignment*

---

## Slide 1: Problem Statement & Value Proposition
**Predict house sale prices in PKR for property buyers, sellers, and real estate professionals across 8 major Pakistani cities using structural and locational features, so that market participants can make fair, data-backed buying, listing, and negotiation decisions without falling victim to market speculation.**

- **Domain**: Real estate valuation across Islamabad, Lahore, Karachi, Rawalpindi, Faisalabad, Multan, Peshawar, and Hyderabad.
- **Task Type**: Supervised Regression with Log-Target Transformation.
- **Target Variable**: House Sale Price in Pakistani Rupees (`Price` in PKR).
- **Core Challenge**: Property prices scale multiplicatively ($Price \propto Area \times City Rate \times Tier$), with extreme right-skewness and real-world data noise.

---

## Slide 2: The Dataset & Quality Audit
- **Data Scope**: 5,000 listings simulating realistic Pakistani housing dynamics with real estate economics.
- **Features Captured**:
  - *Location*: City (8 categories), Neighborhood Tier (Premium, Standard, Budget), Distance to City Center (km).
  - *Size & Structure*: Area (sq.ft: 500 – 7,000), Bedrooms (1–8), Bathrooms (1–7), Floors (1–3).
  - *Condition & Quality*: Age (0–45 years), Physical Condition (4 ordinal levels).
  - *Amenities*: Parking spots (0–3), Garden (binary), Furnished (binary), Gated Community (binary).
- **Data-Entry Error Detection**:
  - Filtered typing errors using **City-level Robust Z-Score** ($MAD$-based rule on price per sq.ft) with threshold $> 6$.
  - Cleaned 15 erroneous rows ($0.30\%$) without discarding genuine luxury listings.

---

## Slide 3: Exploratory Data Analysis (EDA)
- **Insight 1: Multiplicative Price Dynamics**
  - Raw price is heavily right-skewed (skewness $> 3.5$).
  - Taking $\log(1 + Price)$ creates a near-Gaussian distribution (skewness $\approx 0.15$), justifying target log-transformation.
- **Insight 2: Locational Price Premiums**
  - City base rates vary by over $2.5\times$ (Islamabad PKR 15.5k/sq.ft vs Hyderabad PKR 5.8k/sq.ft).
  - Neighborhood tier shifts prices by whole multiples (Premium: $+35\%$, Budget: $-26\%$).
- **Insight 3: Diminishing Returns and Multicollinearity**
  - Area, bedrooms, and bathrooms show high collinearity; linear and regularized estimators handle this better than plain OLS.

---

## Slide 4: Leak-Free Pipeline & Model Comparison
- **Golden Rule**: 80/20 train/test split stratified by city; zero information leakage.
- **Pipeline Architecture**:
  - Feature Engineering: Total rooms, area per bedroom, luxury index, log-area, new-build flag.
  - Imputation: Median for numeric, most-frequent for categorical.
  - Encoders: One-Hot for nominal, Ordinal for condition levels.
  - Target: Wrapped in `TransformedTargetRegressor` with $\log(1+p)$ and $\exp(p)-1$.
- **5-Fold Cross-Validation Benchmark**:
  | Model | CV $R^2$ (Mean) | CV MAE (PKR) | CV MAPE (%) |
  |---|---|---|---|
  | **Dummy Regressor (Mean Baseline)** | -0.0608 | 5,680,100 | 54.2% |
  | **Linear Regression** | 0.9351 | 540,200 | 8.65% |
  | **Ridge Regressor** | **0.9382** | **518,400** | **8.28%** |
  | **HistGradientBoosting** | 0.9324 | 542,100 | 8.62% |
  | **Gradient Boosting** | 0.9295 | 556,300 | 8.84% |
  | **Random Forest** | 0.9218 | 585,000 | 9.31% |

*Key Lesson*: A regularized linear model (Ridge) beat tree ensembles because the underlying data generation in log-space is predominantly linear!

---

## Slide 5: Hyperparameter Tuning & Held-Out Test Evaluation
- **Tuning**:
  - `RandomizedSearchCV` on Ridge regularisation ($\alpha = 1.6037$).
  - Tuned `HistGradientBoosting` (learning rate, max leaf nodes, tree depth, L2 regularization).
  - Created a **Voting Regressor Ensemble** (Ridge + HistGB).
- **Held-Out Test Set Performance (1,000 houses)**:
  - **$R^2$ Score**: **0.9387** (Baseline: $-0.0608$, net $+1.00$ improvement)
  - **MAE**: **PKR 509,098**
  - **Median Absolute Error**: **PKR 307,359**
  - **MAPE**: **8.14%**
  - **Practical Accuracy**:
    - Within $\pm 10\%$ error: **70.3%** of houses
    - Within $\pm 15\%$ error: **87.9%** of houses
    - Within $\pm 20\%$ error: **95.4%** of houses
  - **Bootstrap 95% Confidence Intervals**: $R^2 \in [0.8885, 0.9731]$, $\text{MAPE} \in [7.51\%, 8.89\%]$.

---

## Slide 6: Model Explainability & Conformal Uncertainty
- **Permutation Importance**:
  1. Area (sq.ft) — highest drop in $R^2$ ($0.85$)
  2. City location ($0.46$)
  3. Neighborhood Tier ($0.27$)
  4. Age of property ($0.04$)
- **Conformal Prediction Intervals (80% Guarantee)**:
  - Computed out-of-fold calibration quantile: $q_{\text{hat}} = 0.1225$ ($\approx \pm 13.0\%$).
  - Every prediction is delivered with an actionable lower and upper price band.
  - Empirical test set coverage: **80.1%** (exact match to target!).

---

## Slide 7: Production Deployment & Takeaways
- **Production Artifacts**:
  - Entire pipeline saved in a single `.joblib` file (`house_price_model.joblib`).
  - Model card JSON and interval calibration JSON generated.
  - Zero manual pre-processing required at inference time.
- **Example Prediction**:
  - House: 2,250 sq.ft, 4 Bed, 3 Bath, Premium Lahore, 3 years old.
  - **Estimated Price**: **PKR 15.20 Million**
  - **80% Prediction Band**: **PKR 13.44M – PKR 17.19M**
- **Conclusion**:
  - Simple, regularized models with proper target transformation frequently outperform heavy ensembles.
  - Conformal intervals provide real-world business trust over raw point estimates.
