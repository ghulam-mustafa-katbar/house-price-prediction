"""
Data Generation, Ingestion, and Cleaning Module.
Simulates realistic Pakistani housing market prices across 8 major cities
and handles data-entry errors via robust MAD-based outlier filtering.
"""

from typing import Tuple
import numpy as np
import pandas as pd


CITIES_CONFIG = {
    # city_name: (base_rate_pkr_per_sqft, sampling_probability)
    "Islamabad": (15500, 0.14),
    "Lahore": (13000, 0.22),
    "Karachi": (11500, 0.24),
    "Rawalpindi": (9500, 0.10),
    "Faisalabad": (7500, 0.09),
    "Multan": (6500, 0.07),
    "Peshawar": (7000, 0.08),
    "Hyderabad": (5800, 0.06),
}


def generate_dataset(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic-yet-realistic housing transactions reflecting Pakistani property dynamics.
    
    Price follows a multiplicative structural equation:
    Price = Area^0.93 * BaseRate * TierMult * ConditionMult * Depreciation * DistanceDecay * Amenities * Noise
    """
    rng = np.random.default_rng(seed)
    names = list(CITIES_CONFIG.keys())
    weights = np.array([CITIES_CONFIG[c][1] for c in names])
    weights /= weights.sum()

    city = rng.choice(names, n, p=weights)
    base = np.array([CITIES_CONFIG[c][0] for c in city])

    area = np.clip(rng.lognormal(mean=7.45, sigma=0.40, size=n), 500, 7000).round(-1)
    bedrooms = np.clip(np.round(area / 650 + rng.normal(0, 0.7, n)), 1, 8).astype(int)
    bathrooms = np.clip(np.round(bedrooms * 0.8 + rng.normal(0, 0.6, n)), 1, 7).astype(int)
    floors = rng.choice([1, 2, 3], n, p=[0.50, 0.38, 0.12])
    age = np.clip(rng.gamma(2.2, 4.5, n), 0, 45).round(0)
    dist_cbd = np.clip(rng.gamma(2.5, 3.2, n), 0.5, 40).round(1)
    tier = rng.choice(["Premium", "Standard", "Budget"], n, p=[0.20, 0.50, 0.30])
    condition = rng.choice(["Excellent", "Good", "Average", "Needs Work"], n, p=[0.20, 0.45, 0.28, 0.07])
    parking = rng.choice([0, 1, 2, 3], n, p=[0.15, 0.45, 0.30, 0.10])
    garden = rng.binomial(1, 0.35, n)
    furnished = rng.binomial(1, 0.18, n)
    gated = rng.binomial(1, np.where(tier == "Premium", 0.70, 0.25))

    tier_m = pd.Series(tier).map({"Premium": 1.35, "Standard": 1.0, "Budget": 0.74}).values
    cond_m = pd.Series(condition).map({"Excellent": 1.08, "Good": 1.0, "Average": 0.93, "Needs Work": 0.80}).values

    price = (
        (area ** 0.93)
        * (base / (1500 ** 0.07))
        * tier_m
        * cond_m
        * np.exp(-0.012 * age)
        * np.exp(-0.011 * dist_cbd)
        * (1 + 0.020 * (bedrooms - 3))
        * (1 + 0.025 * (bathrooms - 2))
        * (1 + 0.030 * (floors - 1))
        * (1 + 0.020 * parking)
        * (1 + 0.04 * garden)
        * (1 + 0.05 * furnished)
        * (1 + 0.06 * gated)
        * rng.lognormal(0, 0.09, n)
    )

    # Round price to nearest 100k PKR
    price = (price / 1e5).round() * 1e5

    df = pd.DataFrame({
        "City": city,
        "Neighborhood_Tier": tier,
        "Area_sqft": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Floors": floors,
        "Age_years": age,
        "Dist_to_center_km": dist_cbd,
        "Condition": condition,
        "Parking_spots": parking,
        "Garden": garden,
        "Furnished": furnished,
        "Gated_community": gated,
        "Price": price,
    })

    # Inject real-world missingness
    for col, frac in [
        ("Age_years", 0.04),
        ("Dist_to_center_km", 0.03),
        ("Condition", 0.03),
        ("Parking_spots", 0.02),
    ]:
        idx = rng.choice(n, int(frac * n), replace=False)
        df.loc[idx, col] = np.nan

    # Inject data-entry errors (e.g. typos adding or omitting zeros)
    err_idx = rng.choice(n, 15, replace=False)
    df.loc[err_idx, "Price"] *= rng.choice([0.3, 3.0], 15)

    return df


def audit_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform initial data health checks: data types, missing counts, missing %, and unique count."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(),
    })


def remove_data_entry_outliers(df: pd.DataFrame, threshold: float = 6.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detect and filter erroneous listings using city-level median and median absolute deviation (MAD)
    on price-per-square-foot. Preserves valid luxury properties while purging typing errors.
    """
    df_temp = df.copy()
    ppsf = df_temp["Price"] / df_temp["Area_sqft"]
    med = df_temp.groupby("City")[ppsf.name].transform("median")
    mad = df_temp.groupby("City")[ppsf.name].transform(lambda s: (s - s.median()).abs().median())
    
    robust_z = 0.6745 * (ppsf - med) / mad
    outliers_mask = robust_z.abs() > threshold
    
    outliers = df_temp[outliers_mask]
    clean_df = df_temp[~outliers_mask].reset_index(drop=True)
    return clean_df, outliers
