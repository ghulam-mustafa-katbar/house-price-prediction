"""
Evaluation and Conformal Uncertainty Module.
Calculates key regression metrics (R2, MAE, MedianAE, RMSE, MAPE) and calculates
distribution-free conformal prediction intervals.
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, median_absolute_error, mean_squared_error


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (MAPE) expressed in percent."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate standard regression metrics dictionary."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    
    return {
        "R2": float(r2_score(y_t, y_p)),
        "MAE_PKR": float(mean_absolute_error(y_t, y_p)),
        "MedianAE_PKR": float(median_absolute_error(y_t, y_p)),
        "RMSE_PKR": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "MAPE_pct": float(calculate_mape(y_t, y_p)),
        "Within_10pct": float((np.abs(y_p - y_t) / y_t <= 0.10).mean() * 100),
        "Within_15pct": float((np.abs(y_p - y_t) / y_t <= 0.15).mean() * 100),
        "Within_20pct": float((np.abs(y_p - y_t) / y_t <= 0.20).mean() * 100),
    }


def compute_conformal_quantile(y_train: np.ndarray, oof_predictions: np.ndarray, level: float = 0.80) -> float:
    """
    Calculate conformal non-conformity threshold q_hat from out-of-fold log residuals.
    Provides mathematical guarantees that future predictions fall within the band at rate >= level.
    """
    y_t = np.asarray(y_train)
    oof_p = np.asarray(oof_predictions)
    log_err = np.abs(np.log1p(y_t) - np.log1p(oof_p))
    n = len(log_err)
    rank = min(1.0, np.ceil((n + 1) * level) / n)
    q_hat = float(np.quantile(log_err, rank))
    return q_hat


def apply_prediction_interval(predictions: np.ndarray, q_hat: float) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate lower and upper bound in original PKR terms for a given q_hat."""
    p = np.asarray(predictions)
    lower = np.expm1(np.log1p(p) - q_hat)
    upper = np.expm1(np.log1p(p) + q_hat)
    return lower, upper


def format_pkr(val: float) -> str:
    """Format PKR values in readable Crore / Million representation."""
    if abs(val) >= 1e7:
        return f"PKR {val / 1e7:.2f} Crore"
    elif abs(val) >= 1e6:
        return f"PKR {val / 1e6:.2f} Million"
    elif abs(val) >= 1e5:
        return f"PKR {val / 1e5:.1f} Lakh"
    return f"PKR {val:,.0f}"
