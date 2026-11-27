"""
Unit tests for data generation, feature engineering, and pipeline logic.
"""

import pytest
import numpy as np
import pandas as pd

from src.data import generate_dataset, remove_data_entry_outliers
from src.features import add_features
from src.pipeline import make_model
from src.evaluate import calculate_mape, compute_conformal_quantile, apply_prediction_interval
from sklearn.linear_model import Ridge


def test_data_generation_shape():
    df = generate_dataset(n=100, seed=42)
    assert len(df) == 100
    assert "Price" in df.columns
    assert "City" in df.columns
    assert "Area_sqft" in df.columns


def test_outlier_removal():
    df = generate_dataset(n=200, seed=42)
    clean_df, outliers = remove_data_entry_outliers(df, threshold=6.0)
    assert len(clean_df) <= len(df)
    assert len(clean_df) + len(outliers) == len(df)


def test_feature_engineering_columns():
    df = generate_dataset(n=50, seed=42).drop(columns=["Price"])
    enriched = add_features(df)
    expected_cols = [
        "Total_rooms",
        "Area_per_bedroom",
        "Bath_bed_ratio",
        "Is_new_build",
        "Log_area",
        "Luxury_score",
    ]
    for col in expected_cols:
        assert col in enriched.columns


def test_pipeline_fit_predict():
    df = generate_dataset(n=150, seed=42)
    X = df.drop(columns=["Price"])
    y = df["Price"]
    model = make_model(Ridge(alpha=1.0), scale=True)
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y)
    assert np.all(preds > 0)


def test_conformal_intervals():
    y_true = np.array([10e6, 15e6, 20e6, 25e6])
    y_pred = np.array([10.5e6, 14.2e6, 19.8e6, 26.1e6])
    q_hat = compute_conformal_quantile(y_true, y_pred, level=0.80)
    assert q_hat > 0
    lo, hi = apply_prediction_interval(y_pred, q_hat)
    assert np.all(lo < y_pred)
    assert np.all(hi > y_pred)
