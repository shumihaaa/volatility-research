"""
Loss Functions for Volatility Forecast Evaluation.

Implements MSE, QLIKE, and MAE loss functions for comparing
volatility forecasts. QLIKE is the preferred loss function
following Patton (2011), as it is robust to noise in the
volatility proxy.

Reference:
    Patton, A. (2011). "Volatility forecast comparison using imperfect
    volatility proxies." Journal of Econometrics, 160(1), 246-256.
"""

import numpy as np
from typing import Dict


def mse_loss(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """
    Mean Squared Error loss.
    L(σ², ĥ) = (σ² - ĥ)²
    """
    return (realized - forecast) ** 2


def qlike_loss(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """
    QLIKE loss (Patton, 2011).
    L(σ², ĥ) = ln(ĥ) + σ²/ĥ
    
    This is the ONLY loss function in the MSE family that correctly
    ranks forecasts regardless of the volatility proxy used.
    """
    forecast = np.maximum(forecast, 1e-20)  # prevent log(0)
    return np.log(forecast) + realized / forecast


def mae_loss(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """
    Mean Absolute Error loss.
    L(σ², ĥ) = |σ² - ĥ|
    """
    return np.abs(realized - forecast)


LOSS_FUNCTIONS = {
    "MSE": mse_loss,
    "QLIKE": qlike_loss,
    "MAE": mae_loss,
}


def compute_all_losses(
    realized: np.ndarray, forecast: np.ndarray
) -> Dict[str, float]:
    """Compute mean of all loss functions."""
    return {
        name: float(np.mean(fn(realized, forecast)))
        for name, fn in LOSS_FUNCTIONS.items()
    }
