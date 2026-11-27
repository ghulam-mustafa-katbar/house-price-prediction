"""
Inference Module.
Provides programmatic and Command Line Interface (CLI) methods to predict house prices
with calibrated 80% conformal uncertainty intervals.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import joblib
import pandas as pd
import numpy as np

from .evaluate import format_pkr, apply_prediction_interval


DEFAULT_MODEL_PATH = Path("artifacts/house_price_model.joblib")
DEFAULT_CALIB_PATH = Path("artifacts/interval_calibration.json")


class HousePricePredictor:
    """Production inference wrapper for the trained regression pipeline."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, calib_path: Path = DEFAULT_CALIB_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}. Please train the model first.")
        if not calib_path.exists():
            raise FileNotFoundError(f"Calibration file not found at {calib_path}. Please train the model first.")

        self.model = joblib.load(model_path)
        with open(calib_path, "r") as f:
            calib = json.load(f)
            self.q_hat = calib["log_halfwidth"]
            self.coverage_level = calib.get("coverage_level", 0.80)

    def predict(self, house_data: Dict[str, Any]) -> Tuple[float, float, float]:
        """
        Predict price (PKR) and return (point_estimate, lower_bound, upper_bound).
        """
        df_input = pd.DataFrame([house_data])
        pred = float(self.model.predict(df_input)[0])
        low, high = apply_prediction_interval(np.array([pred]), self.q_hat)
        return pred, float(low[0]), float(high[0])


def main():
    parser = argparse.ArgumentParser(description="Predict Pakistani House Price with Uncertainty")
    parser.add_argument("--city", type=str, default="Lahore", help="City name (e.g., Lahore, Karachi, Islamabad)")
    parser.add_argument("--tier", type=str, default="Premium", choices=["Premium", "Standard", "Budget"])
    parser.add_argument("--area", type=float, default=2250.0, help="Area in square feet")
    parser.add_argument("--bedrooms", type=int, default=4)
    parser.add_argument("--bathrooms", type=int, default=3)
    parser.add_argument("--floors", type=int, default=2)
    parser.add_argument("--age", type=float, default=3.0)
    parser.add_argument("--dist", type=float, default=6.5, help="Distance to city centre in km")
    parser.add_argument("--condition", type=str, default="Good", choices=["Excellent", "Good", "Average", "Needs Work"])
    parser.add_argument("--parking", type=int, default=2)
    parser.add_argument("--garden", type=int, default=1, choices=[0, 1])
    parser.add_argument("--furnished", type=int, default=0, choices=[0, 1])
    parser.add_argument("--gated", type=int, default=1, choices=[0, 1])
    args = parser.parse_args()

    house = {
        "City": args.city,
        "Neighborhood_Tier": args.tier,
        "Area_sqft": args.area,
        "Bedrooms": args.bedrooms,
        "Bathrooms": args.bathrooms,
        "Floors": args.floors,
        "Age_years": args.age,
        "Dist_to_center_km": args.dist,
        "Condition": args.condition,
        "Parking_spots": args.parking,
        "Garden": args.garden,
        "Furnished": args.furnished,
        "Gated_community": args.gated,
    }

    predictor = HousePricePredictor()
    pred, low, high = predictor.predict(house)

    print("\n" + "=" * 50)
    print("🏠 PAKISTAN HOUSE PRICE PREDICTION")
    print("=" * 50)
    print(f"Features      : {house}")
    print(f"Point Estimate: {format_pkr(pred)} (PKR {pred:,.0f})")
    print(f"80% Conf Band : {format_pkr(low)} to {format_pkr(high)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
