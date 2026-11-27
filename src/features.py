"""
Feature Engineering Module.
Contains pure transformers designed to be used safely inside scikit-learn Pipelines.
"""

import numpy as np
import pandas as pd


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Derive domain-relevant real estate features from raw input columns:
    - Total_rooms: Bedrooms + Bathrooms
    - Area_per_bedroom: Area_sqft / max(Bedrooms, 1)
    - Bath_bed_ratio: Bathrooms / max(Bedrooms, 1)
    - Is_new_build: 1 if Age_years < 3, else 0 (preserves NaN)
    - Log_area: Natural logarithm of Area_sqft
    - Luxury_score: Sum of garden, furnished, gated community, and multiple parking
    """
    X = X.copy()
    X["Total_rooms"] = X["Bedrooms"] + X["Bathrooms"]
    X["Area_per_bedroom"] = X["Area_sqft"] / X["Bedrooms"].clip(lower=1)
    X["Bath_bed_ratio"] = X["Bathrooms"] / X["Bedrooms"].clip(lower=1)
    X["Is_new_build"] = (X["Age_years"] < 3).astype(float).where(X["Age_years"].notna())
    X["Log_area"] = np.log(X["Area_sqft"])
    X["Luxury_score"] = (
        X["Garden"]
        + X["Furnished"]
        + X["Gated_community"]
        + (X["Parking_spots"] >= 2).astype(float)
    )
    return X
