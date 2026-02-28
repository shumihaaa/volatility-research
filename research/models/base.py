"""
Abstract base class defining the interface for all volatility models.
Ensures consistent API across GARCH, HAR-RV, Heston, ML, etc.
"""

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from typing import Dict, Optional, Any


class VolatilityModel(ABC):
    """
    Base interface for all volatility models in the framework.
    
    Every model must implement:
        - fit(): estimate parameters from data
        - forecast(): produce h-step-ahead variance forecasts
        - get_params(): return estimated parameters
        - get_diagnostics(): return residual diagnostics
    """

    def __init__(self, name: str):
        self.name = name
        self.is_fitted = False
        self._params: Dict = {}
        self._log_likelihood: Optional[float] = None
        self._n_params: int = 0
        self._n_obs: int = 0

    @abstractmethod
    def fit(self, returns: np.ndarray, **kwargs) -> "VolatilityModel":
        """
        Estimate model parameters from return series.
        
        Args:
            returns: Array of log returns.
        Returns:
            self (for chaining)
        """
        pass

    @abstractmethod
    def forecast(self, horizon: int = 1) -> np.ndarray:
        """
        Produce h-step-ahead conditional variance forecasts.
        
        Args:
            horizon: Number of steps ahead.
        Returns:
            Array of variance forecasts.
        """
        pass

    @abstractmethod
    def get_conditional_variance(self) -> np.ndarray:
        """Return in-sample conditional variance series σ²_t."""
        pass

    @abstractmethod
    def get_params(self) -> Dict[str, float]:
        """Return estimated parameters as a dictionary."""
        pass

    @abstractmethod
    def get_diagnostics(self) -> Dict[str, Any]:
        """
        Return standardized residual diagnostics:
            - standardized_residuals: z_t = ε_t / σ_t
            - ljung_box_z: Ljung-Box test on z_t
            - ljung_box_z2: Ljung-Box test on z²_t
            - qq_data: QQ-plot coordinates
        """
        pass

    def aic(self) -> float:
        """Akaike Information Criterion: -2*LL + 2*k"""
        if self._log_likelihood is None:
            raise ValueError("Model must be fitted first.")
        return -2 * self._log_likelihood + 2 * self._n_params

    def bic(self) -> float:
        """Bayesian Information Criterion: -2*LL + k*ln(n)"""
        if self._log_likelihood is None:
            raise ValueError("Model must be fitted first.")
        return -2 * self._log_likelihood + self._n_params * np.log(self._n_obs)

    def log_likelihood(self) -> float:
        if self._log_likelihood is None:
            raise ValueError("Model must be fitted first.")
        return self._log_likelihood

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame of model parameters and fit statistics."""
        params = self.get_params()
        info = {
            "Model": self.name,
            "Log-Likelihood": self._log_likelihood,
            "AIC": self.aic(),
            "BIC": self.bic(),
            "N_obs": self._n_obs,
            "N_params": self._n_params,
        }
        return {**info, **params}

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return f"{self.name}({status})"
