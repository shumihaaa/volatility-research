"""
Rough Volatility — rBergomi Model (Bayer, Friz, Gatheral 2016)

The key insight (Gatheral, Jaisson, Rosenbaum 2018):
    Log realized volatility behaves like fractional Brownian motion
    with H ≈ 0.1, much rougher than standard BM (H = 0.5).

rBergomi dynamics:
    dS_t = √V_t · S_t · dW_t
    V_t  = ξ₀(t) · exp{η·Ŵ^H_t − ½η²t^{2H}}

where Ŵ^H is the Riemann-Liouville fractional Brownian motion:
    Ŵ^H_t = ∫₀ᵗ (t−s)^{H−1/2} dW_s / Γ(H + 1/2)

Parameters:
    H  — Hurst exponent (≈ 0.1 for equities, measures roughness)
    η  — vol-of-vol parameter
    ρ  — correlation between price and vol Brownian motions
    ξ₀ — forward variance curve (simplified to flat here)

Implements:
    - Fractional Brownian motion simulation via Cholesky
    - rBergomi path simulation
    - Hurst exponent estimation from data (variogram method)
    - Implied volatility smile via Monte Carlo
"""

import numpy as np
from scipy import stats
from scipy.special import gamma as gamma_fn
from typing import Dict, Any, Optional, Tuple
from research.models.base import VolatilityModel


# ═══════════════════════════════════════════════════════════════════
#  FRACTIONAL BROWNIAN MOTION
# ═══════════════════════════════════════════════════════════════════

def fbm_covariance(n: int, H: float, dt: float = 1.0) -> np.ndarray:
    """
    Compute covariance matrix of fractional Brownian motion increments.

    For fBM B^H, the covariance of increments ΔB^H_i, ΔB^H_j is:
        Cov(ΔB^H_i, ΔB^H_j) = 0.5 * (|i-j+1|^{2H} - 2|i-j|^{2H} + |i-j-1|^{2H}) * dt^{2H}
    """
    # Build the covariance matrix using the autocovariance function
    gamma_k = np.zeros(n)
    two_H = 2 * H
    for k in range(n):
        gamma_k[k] = 0.5 * (
            abs(k + 1) ** two_H - 2 * abs(k) ** two_H + abs(k - 1) ** two_H
        ) * dt ** two_H

    # Build Toeplitz covariance matrix
    cov = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cov[i, j] = gamma_k[abs(i - j)]

    return cov


def simulate_fbm_cholesky(
    n: int, H: float, dt: float = 1.0, n_paths: int = 1, rng=None
) -> np.ndarray:
    """
    Simulate fractional Brownian motion increments via Cholesky decomposition.

    Returns:
        Array of shape (n_paths, n) containing fBM increments.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    cov = fbm_covariance(n, H, dt)

    # Add small diagonal for numerical stability
    cov += np.eye(n) * 1e-12

    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # Fallback: eigendecomposition for near-singular matrices
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-12)
        L = eigvecs @ np.diag(np.sqrt(eigvals))

    Z = rng.standard_normal((n_paths, n))
    increments = Z @ L.T

    return increments


def volterra_kernel(t: np.ndarray, H: float) -> np.ndarray:
    """
    Riemann-Liouville kernel: K(t) = t^{H-1/2} / Γ(H + 1/2)
    Used in the Volterra representation of fBM.
    """
    alpha = H - 0.5
    return np.power(np.maximum(t, 1e-30), alpha) / gamma_fn(H + 0.5)


# ═══════════════════════════════════════════════════════════════════
#  rBERGOMI SIMULATION
# ═══════════════════════════════════════════════════════════════════

def simulate_rbergomi(
    S0: float,
    xi0: float,
    eta: float,
    H: float,
    rho: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Simulate rBergomi model paths.

    V_t = ξ₀ · exp{η·Ŵ^H_t − ½η²t^{2H}}
    dS_t = √V_t · S_t · (ρ·dW_t + √(1-ρ²)·dW⊥_t)

    where Ŵ^H_t = ∫₀ᵗ √(2H) · (t-s)^{H-1/2} dW_s

    Args:
        S0: Initial stock price
        xi0: Forward variance level (flat curve, annualized)
        eta: Vol-of-vol
        H: Hurst parameter (0 < H < 0.5 for rough vol)
        rho: Correlation
        T: Time horizon in years
        n_steps: Number of time steps
        n_paths: Number of Monte Carlo paths
        seed: Random seed

    Returns:
        dict with S (n_paths × n_steps+1), V (n_paths × n_steps+1), t
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0, T, n_steps + 1)

    # Step 1: Generate correlated Brownian increments
    # dW (drives both vol and price) and dW⊥ (independent)
    dW = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)
    dW_perp = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)

    # Step 2: Compute the Volterra integral Ŵ^H_t for each path
    # Ŵ^H_t = ∫₀ᵗ √(2H) · (t-s)^{H-1/2} dW_s
    # Discretized: Ŵ^H_{t_n} = √(2H) · Σ_{j=0}^{n-1} ∫_{t_j}^{t_{j+1}} (t_n - s)^{H-1/2} ds · ΔW_j / Δt_j^{1/2}
    # For small dt: ≈ √(2H) · Σ_{j=0}^{n-1} (t_n - t_j)^{H-1/2} · ΔW_j

    W_hat = np.zeros((n_paths, n_steps + 1))
    sqrt_2H = np.sqrt(2 * H)

    for n_idx in range(1, n_steps + 1):
        # Kernel weights: (t_n - t_j)^{H-1/2} for j = 0, ..., n-1
        # But we need to be careful: (t_n - t_j) for j < n
        lags = np.arange(n_idx, 0, -1)  # n, n-1, ..., 1
        kernel = sqrt_2H * (lags * dt) ** (H - 0.5)
        W_hat[:, n_idx] = (dW[:, :n_idx] * kernel[np.newaxis, :]).sum(axis=1)

    # Step 3: Compute variance process
    # V_t = ξ₀ · exp{η·Ŵ^H_t − ½η²·t^{2H}}
    V = np.zeros((n_paths, n_steps + 1))
    V[:, 0] = xi0

    for i in range(1, n_steps + 1):
        t_i = t_grid[i]
        exponent = eta * W_hat[:, i] - 0.5 * eta**2 * t_i ** (2 * H)
        V[:, i] = xi0 * np.exp(exponent)

    # Step 4: Compute stock price
    S = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0

    for i in range(n_steps):
        sqrt_V = np.sqrt(np.maximum(V[:, i], 1e-10))
        # dS/S = √V · (ρ·dW + √(1-ρ²)·dW⊥)
        dlog_S = -0.5 * V[:, i] * dt + sqrt_V * (rho * dW[:, i] + np.sqrt(1 - rho**2) * dW_perp[:, i])
        S[:, i + 1] = S[:, i] * np.exp(dlog_S)

    return {"S": S, "V": V, "t": t_grid, "W_hat": W_hat}


def rbergomi_iv_smile(
    S0: float = 100.0,
    xi0: float = 0.04,
    eta: float = 1.9,
    H: float = 0.1,
    rho: float = -0.7,
    tau: float = 30 / 365,
    moneyness_range: Tuple[float, float] = (0.8, 1.2),
    n_strikes: int = 21,
    n_paths: int = 50000,
    n_steps: int = 100,
    seed: int = 42,
) -> Dict:
    """
    Compute rBergomi implied volatility smile via Monte Carlo.

    Prices calls by MC simulation and inverts Black-Scholes.
    """
    from research.models.heston import implied_vol_from_price, black_scholes_call

    moneyness = np.linspace(moneyness_range[0], moneyness_range[1], n_strikes)
    strikes = S0 * moneyness

    # Simulate paths
    sim = simulate_rbergomi(S0, xi0, eta, H, rho, tau, n_steps, n_paths, seed)
    S_T = sim["S"][:, -1]

    # Price calls by MC
    call_prices = np.zeros(len(strikes))
    for i, K in enumerate(strikes):
        payoff = np.maximum(S_T - K, 0)
        call_prices[i] = np.mean(payoff)

    # Invert to IV
    ivs = implied_vol_from_price(call_prices, S0, strikes, tau, r=0.0)

    return {
        "strikes": strikes,
        "moneyness": moneyness,
        "implied_vols": ivs,
        "call_prices": call_prices,
        "params": {"H": H, "eta": eta, "rho": rho, "xi0": xi0},
        "tau": tau,
        "n_paths": n_paths,
    }


# ═══════════════════════════════════════════════════════════════════
#  HURST EXPONENT ESTIMATION
# ═══════════════════════════════════════════════════════════════════

def estimate_hurst_variogram(
    log_rv: np.ndarray,
    max_lag: int = 60,
    q_values: tuple = (1, 2),
) -> Dict:
    """
    Estimate Hurst exponent from log realized volatility via variogram method.

    Gatheral et al. (2018):
        E[|log(RV_{t+Δ}) − log(RV_t)|^q] ~ Δ^{qH}

    So slope of log(m_q(Δ)) vs log(Δ) gives qH.
    """
    deltas = np.arange(1, max_lag + 1)
    results = {}

    for q in q_values:
        moments = np.zeros(len(deltas))
        for i, delta in enumerate(deltas):
            increments = log_rv[delta:] - log_rv[:-delta]
            moments[i] = np.mean(np.abs(increments) ** q)

        log_deltas = np.log(deltas)
        log_moments = np.log(np.maximum(moments, 1e-30))

        # Fit linear regression: log(m_q) = c + slope * log(Δ)
        slope, intercept, r_val, _, std_err = stats.linregress(log_deltas, log_moments)
        H_est = slope / q

        results[f"q{q}"] = {
            "deltas": deltas,
            "log_deltas": log_deltas,
            "moments": moments,
            "log_moments": log_moments,
            "slope": slope,
            "H_estimate": H_est,
            "r_squared": r_val ** 2,
            "std_err": std_err / q,
        }

    avg_H = np.mean([results[f"q{q}"]["H_estimate"] for q in q_values])

    return {
        **results,
        "average_H": avg_H,
        "is_rough": avg_H < 0.5,
    }


# ═══════════════════════════════════════════════════════════════════
#  rBERGOMI MODEL CLASS (VolatilityModel interface)
# ═══════════════════════════════════════════════════════════════════

class RoughVolModel(VolatilityModel):
    """
    Rough volatility model (rBergomi) estimated from return time series.

    Estimates H from data, then provides:
        - Conditional variance via rough exponential smoothing
        - Multi-step forecasts using fractional dynamics
        - IV smile generation via Monte Carlo
    """

    def __init__(self):
        super().__init__(name="rBergomi")
        self.H = None
        self.eta = None
        self.rho = None
        self.xi0 = None
        self._cond_var = None
        self._returns = None
        self._hurst_results = None

    def fit(self, returns: np.ndarray, **kwargs) -> "RoughVolModel":
        """
        Estimate rBergomi parameters from daily returns.

        Steps:
            1. Compute realized variance proxy from squared returns
            2. Estimate H via variogram on log(RV)
            3. Estimate ρ from return-vol correlation
            4. Estimate η from vol-of-vol
            5. Compute filtered variance path
        """
        self._returns = returns.copy()
        self._n_obs = len(returns)
        n = self._n_obs

        sq_ret = returns ** 2

        # Realized variance: rolling 5-day sum
        rv_5d = np.array([
            np.mean(sq_ret[max(0, i-5):i]) if i >= 5 else np.mean(sq_ret[:max(i, 1)])
            for i in range(1, n + 1)
        ])

        # Step 1: Estimate H from log(RV)
        log_rv = np.log(np.maximum(rv_5d, 1e-10))
        self._hurst_results = estimate_hurst_variogram(log_rv, max_lag=min(60, n // 5))
        self.H = np.clip(self._hurst_results["average_H"], 0.01, 0.49)

        # Step 2: ξ₀ — forward variance (use unconditional daily variance, annualized)
        self.xi0 = np.mean(sq_ret) * 252

        # Step 3: ρ — correlation between returns and vol changes
        rv_changes = np.diff(log_rv)
        aligned_returns = returns[1:len(rv_changes) + 1]
        min_len = min(len(rv_changes), len(aligned_returns))
        if min_len > 10:
            self.rho = float(np.corrcoef(aligned_returns[:min_len], rv_changes[:min_len])[0, 1])
        else:
            self.rho = -0.5
        self.rho = np.clip(self.rho, -0.99, 0.99)

        # Step 4: η — vol-of-vol (from variability of log-RV)
        # Var(log V_t) ≈ η² · t^{2H}, so η ≈ std(Δlog_rv) / dt^H
        dt = 1.0 / 252
        daily_log_rv_std = np.std(rv_changes)
        self.eta = daily_log_rv_std / (dt ** self.H) if dt ** self.H > 0 else 1.0
        self.eta = np.clip(self.eta, 0.1, 5.0)

        # Step 5: Filtered conditional variance
        # Use a rough exponential smoother with power-law kernel weights.
        # Kernel: w(lag) = lag^{H-0.5}, giving more weight to recent observations.
        uncond_daily_var = np.mean(sq_ret[1:])  # exclude anchor row (zero)
        self._cond_var = np.zeros(n)
        self._cond_var[0] = uncond_daily_var  # anchor row gets unconditional

        # Pre-compute kernel weights for max lookback
        max_lb = min(200, n)
        raw_weights = np.array([(j + 1) ** (self.H - 0.5) for j in range(max_lb)])

        MIN_LOOKBACK = 22  # minimum window for stable estimates

        for t in range(1, n):
            lookback = min(t, max_lb)
            if lookback < MIN_LOOKBACK:
                # Not enough history: blend weighted estimate with unconditional
                if lookback > 0:
                    w = raw_weights[:lookback]
                    w = w / w.sum()
                    past = sq_ret[t - lookback:t]
                    # Replace any zeros (anchor row) with unconditional
                    past = np.where(past > 0, past, uncond_daily_var)
                    weighted_est = float(np.dot(w[::-1], past))
                    blend = lookback / MIN_LOOKBACK
                    self._cond_var[t] = blend * weighted_est + (1 - blend) * uncond_daily_var
                else:
                    self._cond_var[t] = uncond_daily_var
            else:
                w = raw_weights[:lookback]
                w = w / w.sum()
                past = sq_ret[t - lookback:t]
                self._cond_var[t] = float(np.dot(w[::-1], past))

        # Ensure positive
        self._cond_var = np.maximum(self._cond_var, 1e-10)

        # Log-likelihood (Gaussian approximation)
        z = returns / np.sqrt(np.maximum(self._cond_var, 1e-16))
        self._log_likelihood = float(-0.5 * np.sum(
            np.log(2 * np.pi) + np.log(np.maximum(self._cond_var, 1e-16)) + z**2
        ))
        self._n_params = 4  # H, η, ρ, ξ₀
        self.is_fitted = True
        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """
        Multi-step variance forecast.

        For rough vol, the forecast mean-reverts slowly due to H < 0.5.
        E[V_{t+h}] ≈ ξ₀ + (V_t - ξ₀) · h^{2H-1} / Γ(2H)

        Returns daily variance forecasts.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        V_current = self._cond_var[-1]
        long_run = self.xi0 / 252  # daily

        forecasts = np.zeros(horizon)
        for h in range(horizon):
            # Power-law decay: slower mean reversion for H < 0.5
            decay = ((h + 1) / 252) ** (2 * self.H - 1) / max(gamma_fn(2 * self.H), 1e-10)
            decay = np.clip(decay, 0, 1)
            forecasts[h] = long_run + (V_current - long_run) * decay

        # Ensure positive
        return np.maximum(forecasts, 1e-10)

    def get_conditional_variance(self) -> np.ndarray:
        """Return filtered conditional variance (daily)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")
        return self._cond_var.copy()

    def get_conditional_volatility(self) -> np.ndarray:
        """Return filtered conditional volatility (daily)."""
        return np.sqrt(self.get_conditional_variance())

    def get_params(self) -> Dict[str, float]:
        return {
            "H": self.H,
            "eta": self.eta,
            "rho": self.rho,
            "xi0": self.xi0,
        }

    def get_diagnostics(self) -> Dict[str, Any]:
        """Return standardized residuals and Hurst estimation details."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        z = self._returns / np.sqrt(np.maximum(self._cond_var, 1e-16))

        from statsmodels.stats.diagnostic import acorr_ljungbox

        sorted_z = np.sort(z)
        n = len(z)
        theoretical = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)

        try:
            lb_z = acorr_ljungbox(z, lags=[10, 20, 50], return_df=True)
            lb_z2 = acorr_ljungbox(z**2, lags=[10, 20, 50], return_df=True)
        except Exception:
            lb_z = lb_z2 = None

        return {
            "standardized_residuals": z,
            "resid_mean": float(np.mean(z)),
            "resid_std": float(np.std(z)),
            "resid_kurtosis": float(stats.kurtosis(z)),
            "qq_empirical": sorted_z,
            "qq_theoretical": theoretical,
            "ljung_box_z": lb_z,
            "ljung_box_z2": lb_z2,
            "hurst_results": self._hurst_results,
        }

    def generate_iv_smile(
        self,
        S0: float = 100.0,
        tau: float = 30 / 365,
        moneyness_range: Tuple[float, float] = (0.8, 1.2),
        n_strikes: int = 21,
        n_paths: int = 50000,
        n_steps: int = 100,
        seed: int = 42,
    ) -> Dict:
        """Generate rBergomi implied volatility smile via MC."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        return rbergomi_iv_smile(
            S0=S0, xi0=self.xi0, eta=self.eta, H=self.H, rho=self.rho,
            tau=tau, moneyness_range=moneyness_range, n_strikes=n_strikes,
            n_paths=n_paths, n_steps=n_steps, seed=seed,
        )

    def persistence(self) -> float:
        """Rough vol has long memory — persistence analog."""
        # For H < 0.5, autocorrelation decays as power law
        # Return approximate 1-day persistence
        return 1 - (1 / 252) ** (1 - 2 * self.H)

    def half_life(self) -> float:
        """Half-life is infinite for rough vol (power-law decay, not exponential)."""
        return float("inf")

    def news_impact_curve(self, n_points: int = 200) -> Dict:
        """Approximate news impact curve from rough vol model."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first.")

        daily_vol = np.sqrt(self.xi0 / 252)
        shocks = np.linspace(-4 * daily_vol, 4 * daily_vol, n_points)

        # Rough vol NIC: variance responds asymmetrically through ρ
        # V_{t+1} ≈ ξ₀/252 · exp(η·ρ·ε / √(ξ₀/252))
        base_var = self.xi0 / 252
        z_scaled = shocks / np.sqrt(base_var) if base_var > 0 else shocks
        cond_var = base_var * np.exp(self.eta * self.rho * z_scaled * (1/252)**self.H)
        cond_var = np.maximum(cond_var, 1e-10)

        return {
            "shocks": shocks,
            "conditional_variance": cond_var,
        }
