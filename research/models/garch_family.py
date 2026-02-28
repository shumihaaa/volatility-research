"""
GARCH Family Models — Discrete-time conditional heteroskedasticity.

Implements:
    - GARCH(1,1)     — Bollerslev (1986)
    - EGARCH(1,1)    — Nelson (1991)
    - GJR-GARCH(1,1) — Glosten, Jagannathan, Runkle (1993)
    - FIGARCH(1,d,1) — Baillie, Bollerslev, Mikkelsen (1996)

All estimated via MLE with Student-t innovations using the `arch` library.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, Optional
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox

from research.models.base import VolatilityModel


class GARCHFamily(VolatilityModel):
    """
    Unified wrapper for GARCH-family models via the `arch` library.
    
    Models:
        GARCH(1,1):    σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
        EGARCH(1,1):   ln(σ²_t) = ω + β·ln(σ²_{t-1}) + α·g(z_{t-1})
        GJR-GARCH(1,1): σ²_t = ω + (α + γ·I_{t-1})·ε²_{t-1} + β·σ²_{t-1}
        FIGARCH(1,d,1): Long-memory extension with fractional integration
    """

    SUPPORTED_MODELS = {"GARCH", "EGARCH", "GJR-GARCH", "FIGARCH"}

    def __init__(
        self,
        model_type: str = "GARCH",
        p: int = 1,
        q: int = 1,
        dist: str = "t",
    ):
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"model_type must be one of {self.SUPPORTED_MODELS}")

        super().__init__(name=f"{model_type}({p},{q})-{dist}")
        self.model_type = model_type
        self.p = p
        self.q = q
        self.dist = dist
        self._arch_model = None
        self._arch_result = None
        self._returns = None

    def fit(self, returns: np.ndarray, **kwargs) -> "GARCHFamily":
        """
        Fit the GARCH model via MLE.
        
        Args:
            returns: Array of log returns (in decimal, e.g., 0.01 for 1%).
                     Internally rescaled to percentage for numerical stability.
        """
        self._returns = returns.copy()
        r_pct = returns * 100  # arch library works better with percentage returns

        # Build arch model specification
        vol_model = self.model_type.replace("-", "")
        if vol_model == "GJRGARCH":
            vol_model = "GARCH"
            o = 1  # GJR has an asymmetry order
        else:
            o = 0

        if self.model_type == "FIGARCH":
            self._arch_model = arch_model(
                r_pct,
                mean="Constant",
                vol="FIGARCH",
                p=self.p,
                q=self.q,
                dist=self.dist,
            )
        elif self.model_type == "EGARCH":
            self._arch_model = arch_model(
                r_pct,
                mean="Constant",
                vol="EGARCH",
                p=self.p,
                o=1,
                q=self.q,
                dist=self.dist,
            )
        elif self.model_type == "GJR-GARCH":
            self._arch_model = arch_model(
                r_pct,
                mean="Constant",
                vol="GARCH",
                p=self.p,
                o=1,
                q=self.q,
                dist=self.dist,
            )
        else:  # Standard GARCH
            self._arch_model = arch_model(
                r_pct,
                mean="Constant",
                vol="GARCH",
                p=self.p,
                q=self.q,
                dist=self.dist,
            )

        # Fit with robust standard errors (Bollerslev-Wooldridge)
        self._arch_result = self._arch_model.fit(
            disp="off",
            options={"maxiter": 1000},
        )

        self._log_likelihood = self._arch_result.loglikelihood
        self._n_params = self._arch_result.num_params
        self._n_obs = len(returns)
        self.is_fitted = True

        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """
        Produce multi-step variance forecasts.
        Returns array of shape (horizon,) with variance forecasts (in decimal²).
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        try:
            fcast = self._arch_result.forecast(horizon=horizon, reindex=False)
            var_data = fcast.variance
            arr = var_data.values if hasattr(var_data, 'values') else np.asarray(var_data)
            return arr[-1, :] / 10000.0
        except ValueError:
            # Some models (EGARCH) don't support analytic multi-horizon forecasts
            # Use simulation-based forecasting or iterative 1-step
            try:
                fcast = self._arch_result.forecast(
                    horizon=horizon, reindex=False, method="simulation",
                    simulations=1000,
                )
                var_data = fcast.variance
                arr = var_data.values if hasattr(var_data, 'values') else np.asarray(var_data)
                return arr[-1, :] / 10000.0
            except Exception:
                # Last resort: repeat 1-step forecast
                fcast = self._arch_result.forecast(horizon=1, reindex=False)
                var_data = fcast.variance
                arr = var_data.values if hasattr(var_data, 'values') else np.asarray(var_data)
                one_step = arr[-1, 0] / 10000.0
                return np.full(horizon, one_step)

    def get_conditional_variance(self) -> np.ndarray:
        """Return in-sample conditional variance σ²_t (in decimal²)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        cv = self._arch_result.conditional_volatility
        arr = cv.values if hasattr(cv, 'values') else np.asarray(cv)
        return arr ** 2 / 10000.0

    def get_conditional_volatility(self) -> np.ndarray:
        """Return in-sample conditional volatility σ_t (in decimal)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        cv = self._arch_result.conditional_volatility
        arr = cv.values if hasattr(cv, 'values') else np.asarray(cv)
        return arr / 100.0

    def get_params(self) -> Dict[str, float]:
        """Return estimated parameters."""
        if not self.is_fitted:
            return {}
        params = dict(self._arch_result.params)
        return params

    def get_param_table(self) -> pd.DataFrame:
        """Return full parameter table with std errors, t-stats, p-values."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        return self._arch_result.summary().tables[1] if hasattr(self._arch_result.summary(), 'tables') else pd.DataFrame({
            "param": list(self._arch_result.params.index) if hasattr(self._arch_result.params, 'index') else list(range(len(self._arch_result.params))),
            "estimate": np.asarray(self._arch_result.params),
            "std_error": np.asarray(self._arch_result.std_err),
            "t_stat": np.asarray(self._arch_result.tvalues),
            "p_value": np.asarray(self._arch_result.pvalues),
        })

    def get_diagnostics(self) -> Dict[str, Any]:
        """Standardized residual diagnostics."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        resid_raw = self._arch_result.resid
        resid = (resid_raw.values if hasattr(resid_raw, 'values') else np.asarray(resid_raw)) / 100.0
        cond_vol = self.get_conditional_volatility()

        # Align lengths
        min_len = min(len(resid), len(cond_vol))
        resid = resid[-min_len:]
        cond_vol = cond_vol[-min_len:]

        # Standardized residuals
        std_resid = resid / cond_vol
        std_resid = std_resid[np.isfinite(std_resid)]

        # Ljung-Box tests
        lb_z = acorr_ljungbox(std_resid, lags=[10, 20], return_df=True)
        lb_z2 = acorr_ljungbox(std_resid ** 2, lags=[10, 20], return_df=True)

        # QQ data
        sorted_z = np.sort(std_resid)
        n = len(sorted_z)
        theoretical = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)

        return {
            "standardized_residuals": std_resid,
            "ljung_box_z": lb_z,
            "ljung_box_z2": lb_z2,
            "qq_empirical": sorted_z,
            "qq_theoretical": theoretical,
            "resid_kurtosis": stats.kurtosis(std_resid),
            "resid_skewness": stats.skew(std_resid),
        }

    def news_impact_curve(self, n_points: int = 200) -> Dict[str, np.ndarray]:
        """
        Compute the News Impact Curve: σ²_t as a function of ε_{t-1}.
        Shows how past shocks of different sign and magnitude affect current vol.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        params = self.get_params()
        cond_var = self.get_conditional_variance()
        avg_var = np.mean(cond_var)

        # Range of shocks: ±4 standard deviations
        shock_range = np.linspace(-4 * np.sqrt(avg_var), 4 * np.sqrt(avg_var), n_points)
        
        if self.model_type == "GARCH":
            omega = params.get("omega", 0)
            alpha = params.get("alpha[1]", 0)
            beta = params.get("beta[1]", 0)
            # σ²_t = ω + α·ε² + β·σ²_{t-1}, using avg_var for σ²_{t-1}
            # Convert: params are in pct space, so omega is in pct²
            nic = omega / 10000 + alpha * shock_range ** 2 + beta * avg_var

        elif self.model_type == "GJR-GARCH":
            omega = params.get("omega", 0)
            alpha = params.get("alpha[1]", 0)
            gamma = params.get("gamma[1]", 0)
            beta = params.get("beta[1]", 0)
            indicator = (shock_range < 0).astype(float)
            nic = omega / 10000 + (alpha + gamma * indicator) * shock_range ** 2 + beta * avg_var

        elif self.model_type == "EGARCH":
            omega = params.get("omega", 0)
            alpha = params.get("alpha[1]", 0)
            gamma = params.get("gamma[1]", 0)
            beta = params.get("beta[1]", 0)
            z = shock_range / np.sqrt(avg_var)
            log_var = omega + beta * np.log(avg_var * 10000) + alpha * (np.abs(z) - np.sqrt(2 / np.pi)) + gamma * z
            nic = np.exp(log_var) / 10000

        else:
            # Fallback: simple quadratic
            nic = avg_var * np.ones_like(shock_range)

        return {
            "shocks": shock_range,
            "conditional_variance": nic,
            "model_type": self.model_type,
        }

    def persistence(self) -> float:
        """
        Compute persistence: α + β for GARCH, or equivalent.
        Persistence < 1 is required for stationarity.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        params = self.get_params()

        if self.model_type == "GARCH":
            return params.get("alpha[1]", 0) + params.get("beta[1]", 0)
        elif self.model_type == "GJR-GARCH":
            return params.get("alpha[1]", 0) + params.get("beta[1]", 0) + 0.5 * params.get("gamma[1]", 0)
        elif self.model_type == "EGARCH":
            return abs(params.get("beta[1]", 0))
        else:
            return params.get("beta[1]", 0)

    def half_life(self) -> float:
        """Half-life of volatility shock in days: ln(2) / (-ln(persistence))."""
        p = self.persistence()
        if 0 < p < 1:
            return np.log(2) / (-np.log(p))
        return np.inf


def fit_all_garch(returns: np.ndarray, dist: str = "t") -> Dict[str, GARCHFamily]:
    """
    Convenience function: fit all four GARCH variants and return dict.
    """
    models = {}
    for model_type in ["GARCH", "EGARCH", "GJR-GARCH", "FIGARCH"]:
        try:
            m = GARCHFamily(model_type=model_type, dist=dist)
            m.fit(returns)
            models[model_type] = m
        except Exception as e:
            print(f"Warning: {model_type} failed to fit: {e}")
    return models


def garch_comparison_table(models: Dict[str, GARCHFamily]) -> pd.DataFrame:
    """Create a comparison table of all fitted GARCH models."""
    rows = []
    for name, model in models.items():
        row = {
            "Model": name,
            "Log-Likelihood": model.log_likelihood(),
            "AIC": model.aic(),
            "BIC": model.bic(),
            "Persistence": model.persistence(),
            "Half-Life (days)": model.half_life(),
        }
        row.update(model.get_params())
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")
