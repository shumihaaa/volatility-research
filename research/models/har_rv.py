"""
HAR-RV Model — Heterogeneous Autoregressive Model of Realized Volatility.
Corsi (2009): "A Simple Approximate Long-Memory Model of Realized Volatility"

RV_t = β_0 + β_D·RV_{t-1} + β_W·RV_{t-5:t-1} + β_M·RV_{t-22:t-1} + ε_t

Extensions:
    - HAR-RV-J: adds jump component J_{t-1}
    - HAR-RV-CJ: separates continuous and jump components

The HAR model captures multi-scale volatility dynamics using a simple OLS
regression, motivated by the Heterogeneous Market Hypothesis: different
trader types (daily, weekly, monthly) create multi-frequency patterns.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, Optional, Tuple
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.diagnostic import acorr_ljungbox

from research.models.base import VolatilityModel


class HARRV(VolatilityModel):
    """
    HAR-RV Model (Corsi, 2009).
    
    Forecasts realized variance at multiple horizons using
    daily, weekly, and monthly realized variance components.
    """

    def __init__(self, include_jumps: bool = False):
        name = "HAR-RV-J" if include_jumps else "HAR-RV"
        super().__init__(name=name)
        self.include_jumps = include_jumps
        self._ols_result = None
        self._rv_daily = None
        self._rv_weekly = None
        self._rv_monthly = None
        self._target = None
        self._last_features = None

    def _prepare_features(
        self, squared_returns: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Construct HAR-RV feature matrix.
        
        Features:
            - RV_D: daily RV (squared return)
            - RV_W: weekly RV (average of past 5 days)
            - RV_M: monthly RV (average of past 22 days)
            - J (optional): jump component proxy
        
        Target: next-day realized variance (squared return at t+1)
        """
        n = len(squared_returns)
        
        rv_d = squared_returns
        rv_w = pd.Series(squared_returns).rolling(5).mean().values
        rv_m = pd.Series(squared_returns).rolling(22).mean().values

        # Valid observations start at index 22 (need 22 days of history)
        start = 22
        end = n - 1  # we need t+1 for target

        X_d = rv_d[start:end]
        X_w = rv_w[start:end]
        X_m = rv_m[start:end]
        y = squared_returns[start + 1 : end + 1]

        features = np.column_stack([X_d, X_w, X_m])
        feature_names = ["RV_daily", "RV_weekly", "RV_monthly"]

        if self.include_jumps:
            # Jump proxy: max(RV - BV, 0) where BV ≈ (π/2) * rolling mean of |r_i|·|r_{i-1}|
            abs_r = np.abs(np.sqrt(squared_returns))
            bv_proxy = (np.pi / 2) * pd.Series(
                abs_r[1:] * abs_r[:-1]
            ).rolling(5).mean().values
            # Pad to align
            bv_proxy = np.concatenate([[np.nan], bv_proxy])
            jump = np.maximum(rv_d - bv_proxy, 0)
            features = np.column_stack([features, jump[start:end]])
            feature_names.append("Jump")

        return features, y, feature_names

    def fit(self, returns: np.ndarray, **kwargs) -> "HARRV":
        """
        Fit HAR-RV via OLS on squared returns.
        
        Args:
            returns: Array of log returns.
        """
        squared_returns = returns ** 2
        features, target, feat_names = self._prepare_features(squared_returns)

        # Remove any NaN rows
        mask = np.all(np.isfinite(features), axis=1) & np.isfinite(target)
        features = features[mask]
        target = target[mask]

        X = add_constant(features)
        self._ols_result = OLS(target, X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})

        self._returns = returns
        self._squared_returns = squared_returns
        self._features = features
        self._target = target
        self._feature_names = feat_names
        self._last_features = features[-1:]

        self._log_likelihood = self._ols_result.llf
        self._n_params = len(self._ols_result.params)
        self._n_obs = len(target)
        self.is_fitted = True

        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """
        Multi-step forecast via direct iteration.
        For h > 1, iteratively forecast using previous forecasts as inputs.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        sq_ret = self._squared_returns
        forecasts = np.zeros(horizon)

        # Current state
        current_d = sq_ret[-1]
        current_w = np.mean(sq_ret[-5:])
        current_m = np.mean(sq_ret[-22:])

        for h in range(horizon):
            features = np.array([[1.0, current_d, current_w, current_m]])
            if self.include_jumps:
                # Simple jump proxy for forecast
                features = np.column_stack([features, [[0.0]]])
            
            fcast = self._ols_result.predict(features)[0]
            forecasts[h] = max(fcast, 1e-10)  # floor at zero

            # Update state for next step
            current_d = fcast
            current_w = (current_w * 4 + fcast) / 5
            current_m = (current_m * 21 + fcast) / 22

        return forecasts

    def forecast_insample(self) -> np.ndarray:
        """Return in-sample fitted values."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        return self._ols_result.fittedvalues

    def get_conditional_variance(self) -> np.ndarray:
        """Return in-sample conditional variance, padded to match input returns length."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        fitted = self._ols_result.fittedvalues
        # Pad the beginning (first 23 observations have no HAR features/target)
        n_returns = len(self._returns)
        n_fitted = len(fitted)
        pad_len = n_returns - n_fitted
        if pad_len > 0:
            # Use unconditional variance for the padded region
            uncond = np.mean(self._squared_returns[1:])  # skip anchor row
            cond_var = np.concatenate([np.full(pad_len, uncond), fitted])
        else:
            cond_var = fitted
        return np.maximum(cond_var, 1e-10)

    def get_params(self) -> Dict[str, float]:
        if not self.is_fitted:
            return {}
        names = ["const"] + self._feature_names
        return {name: val for name, val in zip(names, self._ols_result.params)}

    def get_diagnostics(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        residuals = self._ols_result.resid
        std_resid = residuals / np.std(residuals)

        lb = acorr_ljungbox(std_resid, lags=[10, 20], return_df=True)
        lb2 = acorr_ljungbox(std_resid ** 2, lags=[10, 20], return_df=True)

        sorted_z = np.sort(std_resid)
        n = len(sorted_z)
        theoretical = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)

        return {
            "standardized_residuals": std_resid,
            "resid_mean": float(np.mean(std_resid)),
            "resid_std": float(np.std(std_resid)),
            "ljung_box_z": lb,
            "ljung_box_z2": lb2,
            "qq_empirical": sorted_z,
            "qq_theoretical": theoretical,
            "r_squared": self._ols_result.rsquared,
            "adj_r_squared": self._ols_result.rsquared_adj,
            "resid_kurtosis": stats.kurtosis(std_resid),
        }

    def news_impact_curve(self, n_points: int = 200) -> Dict:
        """
        HAR-RV news impact curve: shows how a return shock at time t
        affects the 1-step-ahead variance forecast.

        Since HAR-RV uses squared returns as input, the response is
        quadratic in the shock (symmetric).
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        daily_vol = np.sqrt(np.mean(self._squared_returns[1:]))
        shocks = np.linspace(-4 * daily_vol, 4 * daily_vol, n_points)

        # Current weekly and monthly RV (held at unconditional)
        uncond = np.mean(self._squared_returns[1:])
        params = self._ols_result.params
        # params: [const, beta_D, beta_W, beta_M, (optional beta_J)]

        cond_var = np.zeros(n_points)
        for i, shock in enumerate(shocks):
            rv_d = shock ** 2
            features = [1.0, rv_d, uncond, uncond]
            if self.include_jumps:
                features.append(0.0)
            cond_var[i] = max(np.dot(params, features), 1e-10)

        return {
            "shocks": shocks,
            "conditional_variance": cond_var,
        }

    def get_regression_summary(self) -> pd.DataFrame:
        """Return OLS coefficient table with HAC standard errors."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        
        names = ["const"] + self._feature_names
        return pd.DataFrame({
            "Parameter": names,
            "Estimate": self._ols_result.params,
            "HAC Std Error": self._ols_result.bse,
            "t-stat": self._ols_result.tvalues,
            "p-value": self._ols_result.pvalues,
        })
