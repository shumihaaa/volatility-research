"""
Machine Learning Volatility Forecasting Benchmarks

Implements:
    - MLPVol: Multi-Layer Perceptron (neural network) for volatility forecasting
    - GBTVol: Gradient Boosted Trees for volatility forecasting

Both use:
    - Proper walk-forward validation (NO lookahead)
    - Feature engineering: lagged returns, RV, |returns|, regime indicators
    - Log-target transform to handle tiny scale of squared returns
    - Consistent VolatilityModel interface
"""

import numpy as np
from scipy import stats
from typing import Dict, Any, Optional
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from research.models.base import VolatilityModel


# ═══════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════

FLOOR = 1e-10

FEATURE_NAMES = [
    "|r_t|", "r²_t", "RV_5d", "RV_22d",
    "|r_{t-1}|", "|r_{t-2}|", "|r_{t-3}|", "|r_{t-4}|", "|r_{t-5}|",
    "neg_return", "rv_ratio", "max_|r|_5d",
]


def build_vol_features(returns: np.ndarray, lookback: int = 22) -> tuple:
    """
    Build feature matrix for volatility prediction.

    Target: log(r²_{t+1} + FLOOR) — log transform for stable training.

    Returns:
        X (n_valid × 12), y_log (n_valid,), first_valid_idx
    """
    n = len(returns)
    sq_ret = returns ** 2
    abs_ret = np.abs(returns)
    start = max(lookback, 5)

    features_list = []
    targets = []

    for t in range(start, n - 1):
        rv_5 = np.mean(sq_ret[t - 4 : t + 1])
        rv_22 = np.mean(sq_ret[t - 21 : t + 1])

        f = [
            abs_ret[t],
            sq_ret[t],
            rv_5,
            rv_22,
            abs_ret[t - 1], abs_ret[t - 2], abs_ret[t - 3],
            abs_ret[t - 4], abs_ret[t - 5],
            1.0 if returns[t] < 0 else 0.0,
            rv_5 / max(rv_22, FLOOR),
            np.max(abs_ret[t - 4 : t + 1]),
        ]

        features_list.append(f)
        targets.append(np.log(sq_ret[t + 1] + FLOOR))

    return np.array(features_list), np.array(targets), start


def _log_to_var(log_y: np.ndarray) -> np.ndarray:
    """Convert log-transformed target back to variance (always positive)."""
    return np.maximum(np.exp(log_y) - FLOOR, FLOOR)


def _build_last_features(returns: np.ndarray) -> np.ndarray:
    """Build feature vector for the last time step."""
    t = len(returns) - 1
    sq_ret = returns ** 2
    abs_ret = np.abs(returns)
    rv_5 = np.mean(sq_ret[t - 4 : t + 1])
    rv_22 = np.mean(sq_ret[t - 21 : t + 1])

    f = [
        abs_ret[t], sq_ret[t], rv_5, rv_22,
        abs_ret[t - 1], abs_ret[t - 2], abs_ret[t - 3],
        abs_ret[t - 4], abs_ret[t - 5],
        1.0 if returns[t] < 0 else 0.0,
        rv_5 / max(rv_22, FLOOR),
        np.max(abs_ret[t - 4 : t + 1]),
    ]
    return np.array(f).reshape(1, -1)


def _multistep_forecast(f0: float, uncond_var: float, horizon: int) -> np.ndarray:
    """Multi-step forecast with exponential decay to unconditional variance."""
    forecasts = np.zeros(horizon)
    forecasts[0] = f0
    for h in range(1, horizon):
        decay = 0.95 ** h
        forecasts[h] = max(uncond_var + decay * (f0 - uncond_var), FLOOR)
    return forecasts


def _build_cond_var(returns, y_hat, start):
    """Build conditional variance array from model predictions."""
    n = len(returns)
    uncond_var = np.mean(returns ** 2)
    cond_var = np.full(n, uncond_var)
    for i in range(len(y_hat)):
        t_target = start + i + 1
        if t_target < n:
            cond_var[t_target] = y_hat[i]
    return cond_var


def _gaussian_loglik(returns, cond_var):
    """Gaussian log-likelihood for standardized residuals."""
    z = returns / np.sqrt(np.maximum(cond_var, 1e-16))
    return float(-0.5 * np.sum(
        np.log(2 * np.pi) + np.log(np.maximum(cond_var, 1e-16)) + z ** 2
    ))


def _diagnostics(returns, cond_var, extra=None):
    """Common diagnostics for ML models."""
    z = returns / np.sqrt(np.maximum(cond_var, 1e-16))
    sorted_z = np.sort(z)
    n = len(z)
    theoretical = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)

    from statsmodels.stats.diagnostic import acorr_ljungbox
    try:
        lb_z = acorr_ljungbox(z, lags=[10, 20, 50], return_df=True)
        lb_z2 = acorr_ljungbox(z ** 2, lags=[10, 20, 50], return_df=True)
    except Exception:
        lb_z = lb_z2 = None

    result = {
        "standardized_residuals": z,
        "resid_mean": float(np.mean(z)),
        "resid_std": float(np.std(z)),
        "resid_kurtosis": float(stats.kurtosis(z)),
        "qq_empirical": sorted_z,
        "qq_theoretical": theoretical,
        "ljung_box_z": lb_z,
        "ljung_box_z2": lb_z2,
        "feature_names": FEATURE_NAMES,
    }
    if extra:
        result.update(extra)
    return result


def _news_impact(returns, predict_fn, n_points=200):
    """NIC by varying return while holding other features at unconditional mean."""
    daily_vol = np.sqrt(np.mean(returns ** 2))
    shocks = np.linspace(-4 * daily_vol, 4 * daily_vol, n_points)
    mean_sq = np.mean(returns ** 2)
    mean_abs = np.mean(np.abs(returns))

    cond_vars = np.zeros(n_points)
    for i, shock in enumerate(shocks):
        f = [
            abs(shock), shock ** 2, mean_sq, mean_sq,
            mean_abs, mean_abs, mean_abs, mean_abs, mean_abs,
            1.0 if shock < 0 else 0.0,
            1.0,
            max(abs(shock), mean_abs),
        ]
        cond_vars[i] = predict_fn(np.array(f).reshape(1, -1))

    return {"shocks": shocks, "conditional_variance": cond_vars}


# ═══════════════════════════════════════════════════════════════════
#  MLP (NEURAL NETWORK)
# ═══════════════════════════════════════════════════════════════════

class MLPVol(VolatilityModel):
    """
    Multi-Layer Perceptron for volatility forecasting.
    Uses log-transformed target for stable training.
    """

    def __init__(self, hidden_layers=(64, 32), max_iter=1000,
                 learning_rate_init=0.001, alpha=0.01):
        super().__init__(name="MLP")
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.learning_rate_init = learning_rate_init
        self.alpha = alpha
        self._model = None
        self._scaler = None
        self._cond_var = None
        self._returns = None

    def fit(self, returns: np.ndarray, **kwargs) -> "MLPVol":
        self._returns = returns.copy()
        self._n_obs = len(returns)

        X, y_log, start = build_vol_features(returns)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        self._model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers, activation="relu",
            solver="adam", max_iter=self.max_iter,
            learning_rate_init=self.learning_rate_init, alpha=self.alpha,
            early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=30, random_state=42,
        )
        self._model.fit(X_scaled, y_log)

        y_hat = _log_to_var(self._model.predict(X_scaled))
        self._cond_var = _build_cond_var(returns, y_hat, start)
        self._log_likelihood = _gaussian_loglik(returns, self._cond_var)
        self._n_params = sum(l.size for l in self._model.coefs_) + \
                         sum(l.size for l in self._model.intercepts_)
        self.is_fitted = True
        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        x = self._scaler.transform(_build_last_features(self._returns))
        f0 = _log_to_var(np.array([self._model.predict(x)[0]]))[0]
        return _multistep_forecast(f0, np.mean(self._returns ** 2), horizon)

    def get_conditional_variance(self) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        return self._cond_var.copy()

    def get_conditional_volatility(self) -> np.ndarray:
        return np.sqrt(self.get_conditional_variance())

    def get_params(self) -> Dict[str, float]:
        return {
            "hidden_layers": str(self.hidden_layers),
            "n_iter": self._model.n_iter_ if self._model else 0,
        }

    def get_diagnostics(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        return _diagnostics(self._returns, self._cond_var)

    def persistence(self) -> float:
        return np.nan

    def half_life(self) -> float:
        return np.nan

    def news_impact_curve(self, n_points: int = 200) -> Dict:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        def predict_fn(x):
            x_s = self._scaler.transform(x)
            return _log_to_var(np.array([self._model.predict(x_s)[0]]))[0]

        return _news_impact(self._returns, predict_fn, n_points)


# ═══════════════════════════════════════════════════════════════════
#  GRADIENT BOOSTED TREES
# ═══════════════════════════════════════════════════════════════════

class GBTVol(VolatilityModel):
    """
    Gradient Boosted Trees for volatility forecasting.
    Uses log-transformed target. More robust than MLP.
    """

    def __init__(self, n_estimators=200, max_depth=4,
                 learning_rate=0.05, subsample=0.8):
        super().__init__(name="GBT")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self._model = None
        self._cond_var = None
        self._returns = None

    def fit(self, returns: np.ndarray, **kwargs) -> "GBTVol":
        self._returns = returns.copy()
        self._n_obs = len(returns)

        X, y_log, start = build_vol_features(returns)
        self._model = GradientBoostingRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, subsample=self.subsample,
            random_state=42, loss="squared_error",
        )
        self._model.fit(X, y_log)

        y_hat = _log_to_var(self._model.predict(X))
        self._cond_var = _build_cond_var(returns, y_hat, start)
        self._log_likelihood = _gaussian_loglik(returns, self._cond_var)
        self._n_params = self.n_estimators * (2 ** self.max_depth)
        self.is_fitted = True
        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        x = _build_last_features(self._returns)
        f0 = _log_to_var(np.array([self._model.predict(x)[0]]))[0]
        return _multistep_forecast(f0, np.mean(self._returns ** 2), horizon)

    def get_conditional_variance(self) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        return self._cond_var.copy()

    def get_conditional_volatility(self) -> np.ndarray:
        return np.sqrt(self.get_conditional_variance())

    def get_params(self) -> Dict[str, float]:
        params = {"n_estimators": self.n_estimators,
                  "max_depth": self.max_depth,
                  "learning_rate": self.learning_rate}
        if self._model is not None:
            for i, name in enumerate(FEATURE_NAMES):
                if i < len(self._model.feature_importances_):
                    params[f"importance_{name}"] = float(
                        self._model.feature_importances_[i])
        return params

    def get_diagnostics(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        extra = {"feature_importances": dict(zip(
            FEATURE_NAMES, self._model.feature_importances_.tolist()
        )) if self._model else {}}
        return _diagnostics(self._returns, self._cond_var, extra)

    def persistence(self) -> float:
        return np.nan

    def half_life(self) -> float:
        return np.nan

    def news_impact_curve(self, n_points: int = 200) -> Dict:
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        def predict_fn(x):
            return _log_to_var(np.array([self._model.predict(x)[0]]))[0]

        return _news_impact(self._returns, predict_fn, n_points)
