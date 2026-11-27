"""
Model Training and Hyperparameter Tuning Pipeline.
Trains baseline, regularized, and tree models, builds an ensemble champion,
calibrates conformal prediction intervals, and persists serialized artifacts.
"""

import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, KFold, cross_validate, RandomizedSearchCV, cross_val_predict
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, VotingRegressor
from sklearn.base import clone

from .data import generate_dataset, remove_data_entry_outliers
from .pipeline import make_model
from .evaluate import evaluate_predictions, compute_conformal_quantile


SEED = 42
ARTIFACTS_DIR = Path("artifacts")
DATA_DIR = Path("data")


def run_training_pipeline():
    print("🚀 Starting Pakistan House Price Training Pipeline...")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate & Clean Data
    print("Step 1: Generating realistic synthetic dataset (N=5,000)...")
    raw_df = generate_dataset(n=5000, seed=SEED)
    data_path = DATA_DIR / "house_prices_5000.csv"
    raw_df.to_csv(data_path, index=False)
    print(f"Saved raw dataset to {data_path} ({len(raw_df)} rows)")

    clean_df, outliers = remove_data_entry_outliers(raw_df, threshold=6.0)
    print(f"Step 2: Cleaned data. Removed {len(outliers)} entry anomalies ({len(outliers)/len(raw_df):.2%}). Clean size: {len(clean_df)}")

    # 2. Train-Test Split (80/20 stratified by city)
    TARGET = "Price"
    X = clean_df.drop(columns=[TARGET])
    y = clean_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=X["City"]
    )
    print(f"Step 3: Train-Test Split completed. Train: {len(X_train):,}, Test: {len(X_test):,}")

    # 3. Candidate Benchmark
    print("Step 4: Evaluating candidate models using 5-Fold Cross-Validation...")
    candidates = {
        "Dummy (mean)": make_model(DummyRegressor(strategy="mean")),
        "Linear Regression": make_model(LinearRegression()),
        "Ridge": make_model(Ridge(alpha=1.0)),
        "Random Forest": make_model(RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=SEED), scale=False),
        "Gradient Boosting": make_model(GradientBoostingRegressor(random_state=SEED), scale=False),
        "HistGradientBoosting": make_model(HistGradientBoostingRegressor(random_state=SEED), scale=False),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "mape": "neg_mean_absolute_percentage_error",
    }

    cv_summary = []
    for name, model in candidates.items():
        t0 = time.time()
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        elapsed = time.time() - t0
        cv_summary.append({
            "Model": name,
            "CV_R2": float(scores["test_r2"].mean()),
            "CV_MAE": float(-scores["test_mae"].mean()),
            "CV_RMSE": float(-scores["test_rmse"].mean()),
            "CV_MAPE": float(-scores["test_mape"].mean() * 100),
            "Time_sec": round(elapsed, 2),
        })

    cv_df = pd.DataFrame(cv_summary).sort_values("CV_R2", ascending=False)
    print("\n--- Cross-Validation Benchmark ---")
    print(cv_df.to_string(index=False))

    # 4. Hyperparameter Tuning
    print("\nStep 5: Hyperparameter Tuning (Ridge & HistGradientBoosting)...")
    ridge_search = RandomizedSearchCV(
        make_model(Ridge()),
        {"regressor__model__alpha": np.logspace(-3, 2, 40)},
        n_iter=20,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=-1,
    )
    ridge_search.fit(X_train, y_train)
    best_alpha = float(ridge_search.best_params_["regressor__model__alpha"])
    print(f"Tuned Ridge best alpha: {best_alpha:.4f}")

    hgb_param_dist = {
        "regressor__model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "regressor__model__max_iter": [200, 400, 600],
        "regressor__model__max_depth": [None, 3, 5],
        "regressor__model__max_leaf_nodes": [15, 31],
        "regressor__model__min_samples_leaf": [10, 20],
        "regressor__model__l2_regularization": [0.0, 0.1, 1.0],
    }
    hgb_search = RandomizedSearchCV(
        make_model(HistGradientBoostingRegressor(random_state=SEED, early_stopping=False), scale=False),
        hgb_param_dist,
        n_iter=15,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=-1,
    )
    hgb_search.fit(X_train, y_train)
    hgb_best_params = {k.split("__")[-1]: v for k, v in hgb_search.best_params_.items()}
    print(f"Tuned HistGradientBoosting best params: {hgb_best_params}")

    # 5. Ensemble & Champion
    print("\nStep 6: Building Voting Ensemble and selecting Champion...")
    ensemble = make_model(
        VotingRegressor([
            ("ridge", Ridge(alpha=best_alpha)),
            ("hgb", HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **hgb_best_params)),
        ]),
        scale=True,
    )

    models_to_test = {
        "Ridge (tuned)": ridge_search.best_estimator_,
        "HistGB (tuned)": hgb_search.best_estimator_,
        "Ensemble (Ridge + HistGB)": ensemble,
    }

    tuned_cv = []
    for name, mdl in models_to_test.items():
        s = cross_validate(mdl, X_train, y_train, cv=KFold(5, shuffle=True, random_state=11), scoring=scoring, n_jobs=1)
        tuned_cv.append({
            "Model": name,
            "CV_R2": float(s["test_r2"].mean()),
            "CV_MAE": float(-s["test_mae"].mean()),
            "CV_MAPE": float(-s["test_mape"].mean() * 100),
        })

    tuned_df = pd.DataFrame(tuned_cv).sort_values("CV_R2", ascending=False)
    champion_name = tuned_df.iloc[0]["Model"]
    print(f"🏆 Champion selected by CV: {champion_name}")

    champion_model = models_to_test[champion_name]
    champion_model.fit(X_train, y_train)

    # 6. Final Evaluation on Held-Out Test Set
    print("\nStep 7: Final Evaluation on Held-Out Test Set (1,000 houses)...")
    test_preds = champion_model.predict(X_test)
    metrics = evaluate_predictions(y_test, test_preds)
    print("=" * 45)
    print("HELD-OUT TEST SET METRICS:")
    print("=" * 45)
    for k, v in metrics.items():
        if "PKR" in k:
            print(f"{k:>18}: PKR {v:,.2f}")
        elif "pct" in k:
            print(f"{k:>18}: {v:.2f}%")
        else:
            print(f"{k:>18}: {v:.4f}")
    print("=" * 45)

    # 7. Conformal Prediction Calibration
    print("\nStep 8: Calibrating Conformal Uncertainty Intervals (80% level)...")
    oof_preds = cross_val_predict(clone(champion_model), X_train, y_train, cv=cv, n_jobs=1)
    q_hat = compute_conformal_quantile(y_train, oof_preds, level=0.80)
    print(f"Calibrated conformal log half-width: {q_hat:.4f} (approx ±{(np.exp(q_hat)-1)*100:.1f}%)")

    # 8. Persist Artifacts
    print("\nStep 9: Persisting model and metadata...")
    model_file = ARTIFACTS_DIR / "house_price_model.joblib"
    joblib.dump(champion_model, model_file, compress=3)

    calib_file = ARTIFACTS_DIR / "interval_calibration.json"
    with open(calib_file, "w") as f:
        json.dump({"log_halfwidth": float(q_hat), "coverage_level": 0.80}, f, indent=2)

    card_file = ARTIFACTS_DIR / "model_card.json"
    meta = {
        "model_name": "Pakistan House Price Regressor",
        "champion": champion_name,
        "test_R2": round(metrics["R2"], 4),
        "test_MAE_PKR": round(metrics["MAE_PKR"], 2),
        "test_RMSE_PKR": round(metrics["RMSE_PKR"], 2),
        "test_MAPE_pct": round(metrics["MAPE_pct"], 2),
        "within_10pct": round(metrics["Within_10pct"], 1),
        "within_15pct": round(metrics["Within_15pct"], 1),
        "within_20pct": round(metrics["Within_20pct"], 1),
        "features": list(X.columns),
        "target_transform": "log1p(Price)",
    }
    with open(card_file, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Artifacts successfully saved to {ARTIFACTS_DIR}/")
    print("🎉 Pipeline run complete!")


if __name__ == "__main__":
    run_training_pipeline()
