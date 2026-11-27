"""
Leak-Free Pipeline Architecture.
Constructs ColumnTransformers and TransformedTargetRegressors ensuring strict separation
between training and inference transformations.
"""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
import numpy as np

from .features import add_features


NOMINAL_COLS = ["City", "Neighborhood_Tier"]
ORDINAL_COLS = ["Condition"]
ORDINAL_ORDER = [["Needs Work", "Average", "Good", "Excellent"]]

ENGINEERED_COLS = [
    "Total_rooms",
    "Area_per_bedroom",
    "Bath_bed_ratio",
    "Is_new_build",
    "Log_area",
    "Luxury_score",
]

RAW_NUMERIC_COLS = [
    "Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Floors",
    "Age_years",
    "Dist_to_center_km",
    "Parking_spots",
    "Garden",
    "Furnished",
    "Gated_community",
]

NUMERIC_INPUT_COLS = RAW_NUMERIC_COLS + ENGINEERED_COLS


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric, nominal, and ordinal columns."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer([
        (
            "numeric",
            Pipeline(num_steps),
            NUMERIC_INPUT_COLS,
        ),
        (
            "nominal",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            NOMINAL_COLS,
        ),
        (
            "ordinal",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ordinal",
                    OrdinalEncoder(
                        categories=ORDINAL_ORDER,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]),
            ORDINAL_COLS,
        ),
    ])


def make_model(estimator, scale: bool = True) -> TransformedTargetRegressor:
    """
    Wrap feature engineering, preprocessing, and estimator inside a leak-free pipeline
    with log1p target transformation and expm1 inverse.
    """
    pipe = Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", make_preprocessor(scale=scale)),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(
        regressor=pipe,
        func=np.log1p,
        inverse_func=np.expm1,
    )
