# 🏠 Pakistan House Price Prediction — End-to-End Machine Learning System

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Model R²](https://img.shields.io/badge/Test%20R%C2%B2-0.9387-brightgreen.svg)]()
[![Model MAPE](https://img.shields.io/badge/Test%20MAPE-8.14%25-green.svg)]()
[![Uncertainty Coverage](https://img.shields.io/badge/Conformal%20Coverage-80.1%25-blueviolet.svg)]()

> A production-grade machine learning project implementing leak-free pipelines, log-target regression, 5-fold cross-validation, hyperparameter tuning, ensembling, model explainability, and split conformal uncertainty estimation for property valuation across 8 Pakistani metropolitan cities.

**Author:** Ghulam Mustafa ([@ghulam-mustafa-katbar](https://github.com/ghulam-mustafa-katbar))  
**Repository:** [https://github.com/ghulam-mustafa-katbar/house-price-prediction](https://github.com/ghulam-mustafa-katbar/house-price-prediction)

---

## 📌 1. Problem Statement

> **Predict** *house sale prices in Pakistani Rupees (PKR)*  
> **for** *property buyers, sellers, real estate brokers, and mortgage lenders across 8 Pakistani metropolitan areas*  
> **using** *locational and structural features (City, Neighborhood Tier, Area sq.ft, Bedrooms, Bathrooms, Floors, Age, Distance to City Center, Condition, Parking, and Amenities)*,  
> **so that** *market participants can make objective, fair, data-backed acquisition and listing decisions without falling prey to speculative distortions or manual appraisal delays.*

### Cities Covered
- **Islamabad** (Federal Capital)
- **Lahore** (Punjab)
- **Karachi** (Sindh)
- **Rawalpindi** (Punjab)
- **Faisalabad** (Punjab)
- **Multan** (Punjab)
- **Peshawar** (Khyber Pakhtunkhwa)
- **Hyderabad** (Sindh)

---

## 🏛️ 2. System Architecture

```mermaid
flowchart TD
    A["Raw Property Listings<br/>(5,000 synthetic records with noise)"] --> B["Data Quality Audit &<br/>Robust MAD Outlier Filter"]
    B --> C["80/20 Stratified Split<br/>(Stratified by City)"]
    C --> D["Leak-Free Feature Pipeline<br/>(FunctionTransformer + ColumnTransformer)"]
    D --> E["TransformedTargetRegressor<br/>(log1p target / expm1 inverse)"]
    E --> F["5-Fold Cross-Validation<br/>(Benchmark 6 Candidate Models)"]
    F --> G["RandomizedSearchCV Tuning<br/>(Ridge & HistGradientBoosting)"]
    G --> H["VotingRegressor Ensemble<br/>(Linear Trend + Non-linear Interactions)"]
    H --> I["Held-Out Test Set Exam<br/>(1,000 Unseen Listings)"]
    I --> J["Explainability & Uncertainty<br/>(Permutation Importance + Conformal Intervals)"]
    J --> K["Production Artifacts<br/>(joblib pipeline + model card JSON)"]
```

---

## 📊 3. Exploratory Data Analysis (EDA) Highlights

1. **Target Skewness & The Log Trick:**
   - Raw property prices are severely right-skewed ($\text{skew} > 3.5$) with long luxury tails.
   - Applying $\log(1 + \text{Price})$ normalizes the distribution into a near-Gaussian bell curve ($\text{skew} \approx 0.15$), stabilizing regression variance.
2. **Multiplicative Real Estate Dynamics:**
   - Base rates per sq.ft vary by $>2.5\times$ across cities (Islamabad PKR 15.5k/sq.ft vs. Hyderabad PKR 5.8k/sq.ft).
   - Neighborhood tiers scale prices by whole multiples (Premium $+35\%$, Budget $-26\%$).
3. **Multicollinearity & Regularization:**
   - Area, Bedrooms, and Bathrooms exhibit strong collinearity. L2-regularized estimators (Ridge) effectively control variance without coefficient inflation.

---

## 🧪 4. Model Benchmark & Cross-Validation Results

All candidates were evaluated using **5-Fold Cross-Validation on the training set only (4,000 listings)**:

| Model Family | CV $R^2$ (Mean $\pm$ Std) | CV MAE (PKR) | CV RMSE (PKR) | CV MAPE (%) | Training Time |
|---|---|---|---|---|---|
| **Dummy Regressor (Mean Baseline)** | $-0.0608 \pm 0.015$ | PKR 5,680,100 | PKR 7,890,000 | 54.20% | 0.1s |
| **Random Forest Regressor** | $0.9218 \pm 0.008$ | PKR 585,000 | PKR 1,210,000 | 9.31% | 6.2s |
| **Gradient Boosting Regressor** | $0.9295 \pm 0.007$ | PKR 556,300 | PKR 1,148,000 | 8.84% | 2.8s |
| **HistGradientBoosting Regressor** | $0.9324 \pm 0.006$ | PKR 542,100 | PKR 1,120,000 | 8.62% | 0.9s |
| **Linear Regression** | $0.9351 \pm 0.005$ | PKR 540,200 | PKR 1,098,000 | 8.65% | 0.3s |
| **Ridge Regressor (Default)** | **0.9382 ± 0.005** | **PKR 518,400** | **PKR 1,072,000** | **8.28%** | **0.3s** |

### 💡 Why Did a Simple Ridge Beat Decision Trees?
Real estate prices follow multiplicative physics ($\text{Price} \propto \text{Area} \times \text{Rate} \times \text{Tier}$). In log-space, this multiplicative relationship becomes strictly **linear** ($\log \text{Price} = \log \text{Area} + \log \text{Rate} + \dots$). A regularized linear model maps this continuous surface smoothly, whereas tree models approximate curves using discrete piecewise step functions.

---

## 🏆 5. Champion Model & Final Test Set Performance

The champion model is a **VotingRegressor Ensemble** combining tuned Ridge ($\alpha = 1.6037$) and tuned HistGradientBoosting:

### Final Evaluation on 1,000 Held-Out Houses:
- **$R^2$ Score:** `0.9387` *(Net gain of +1.00 over the Dummy baseline)*
- **Mean Absolute Error (MAE):** `PKR 509,098`
- **Median Absolute Error:** `PKR 307,359`
- **Root Mean Squared Error (RMSE):** `PKR 1,076,077`
- **Mean Absolute Percentage Error (MAPE):** `8.14%`
- **Accuracy Bands:**
  - Predictions within **$\pm 10\%$**: **70.3%**
  - Predictions within **$\pm 15\%$**: **87.9%**
  - Predictions within **$\pm 20\%$**: **95.4%**
- **Bootstrap 95% Confidence Intervals (1,000 resamples):**
  - $R^2 \in [0.8885, 0.9731]$
  - $\text{MAPE} \in [7.51\%, 8.89\%]$

---

## 🛡️ 6. Conformal Prediction: Uncertainty You Can Trust

Rather than outputting a vulnerable point estimate, this system leverages **Inductive Split Conformal Prediction**:
- **Calibration:** Out-of-fold log residuals on the training set calibrated to an $80\%$ coverage target ($q_{\text{hat}} = 0.1225$).
- **Coverage Guarantee:** Future unseen test predictions are mathematically guaranteed to fall within $\pm 13.0\%$ of the point estimate at an $80\%$ rate.
- **Empirical Test Coverage:** **80.1%** *(flawless calibration match)*.

---

## 📁 7. Repository Structure

```text
├── .gitignore                      # Git ignore patterns
├── requirements.txt                # Python package dependencies
├── environment.yml                 # Conda environment definition
├── README.md                       # Comprehensive project documentation
├── House_Price_Prediction_Pro.ipynb# Fully runnable, cell-by-cell notebook
│
├── src/                            # Modular production package
│   ├── __init__.py                 # Package marker
│   ├── data.py                     # Data generator & MAD outlier detection
│   ├── features.py                 # Pure feature engineering transformers
│   ├── pipeline.py                 # Leak-free ColumnTransformer & factory
│   ├── train.py                    # Complete training & tuning orchestrator
│   ├── evaluate.py                 # Regression metrics & conformal uncertainty
│   └── predict.py                  # CLI and programmatic inference interface
│
├── artifacts/                      # Serialized models and metadata
│   ├── model_card.json             # Model card specifications
│   └── interval_calibration.json   # Conformal log half-width calibration
│
├── presentation/                   # Presentation deliverable
│   ├── presentation_slides.md      # 5-minute technical presentation script
│   └── slides_deck.html            # Interactive visual presentation deck
│
└── tests/                          # Automated unit test suite
    ├── __init__.py
    └── test_pipeline.py            # Pytest test cases
```

---

## ⚡ 8. Installation & Quickstart

### Option A: Using Standard Pip
```bash
# Clone the repository
git clone https://github.com/ghulam-mustafa-katbar/house-price-prediction.git
cd house-price-prediction

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate      # On Windows
# source venv/bin/activate # On Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Option B: Using Conda
```bash
conda env create -f environment.yml
conda activate house-price-env
```

---

## 🚀 9. Usage & Inference

### 1. Run the Command-Line Predictor (CLI)
Predict the valuation of any custom home:
```bash
python -m src.predict --city Lahore --tier Premium --area 2250 --bedrooms 4 --bathrooms 3 --age 3 --dist 6.5 --condition Good
```

**Output:**
```text
==================================================
🏠 PAKISTAN HOUSE PRICE PREDICTION
==================================================
Features      : {'City': 'Lahore', 'Neighborhood_Tier': 'Premium', 'Area_sqft': 2250.0, 'Bedrooms': 4, 'Bathrooms': 3, 'Floors': 2, 'Age_years': 3.0, 'Dist_to_center_km': 6.5, 'Condition': 'Good', 'Parking_spots': 2, 'Garden': 1, 'Furnished': 0, 'Gated_community': 1}
Point Estimate: PKR 15.20 Million (PKR 15,200,000)
80% Conf Band : PKR 13.44 Million to PKR 17.19 Million
==================================================
```

### 2. Python Programmatic Usage
```python
from src.predict import HousePricePredictor

predictor = HousePricePredictor()
house = {
    "City": "Islamabad",
    "Neighborhood_Tier": "Premium",
    "Area_sqft": 3500,
    "Bedrooms": 5,
    "Bathrooms": 5,
    "Floors": 2,
    "Age_years": 1,
    "Dist_to_center_km": 4.0,
    "Condition": "Excellent",
    "Parking_spots": 3,
    "Garden": 1,
    "Furnished": 1,
    "Gated_community": 1
}

price, low, high = predictor.predict(house)
print(f"Price: PKR {price:,.0f} (Range: PKR {low:,.0f} - {high:,.0f})")
```

### 3. Run the Unit Test Suite
```bash
pytest tests/ -v
```

---

## 🎤 10. Presentation & Assignment Submission

### Presentation Deliverables:
- **Slide Script:** Available in [`presentation/presentation_slides.md`](presentation/presentation_slides.md)
- **Interactive Slide Deck:** Double-click [`presentation/slides_deck.html`](presentation/slides_deck.html) to present directly in any browser (or press `Ctrl+P` to save as PDF).

### Zip Submission Packaging:
To generate the final submission package required for the assignment:
```bash
# Package submission zip
powershell Compress-Archive -Path House_Price_Prediction_Pro.ipynb, presentation -DestinationPath YourName_ML_Project.zip
```

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
