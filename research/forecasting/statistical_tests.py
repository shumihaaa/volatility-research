"""
Statistical Tests for Volatility Forecast Comparison.

Implements:
    1. Mincer-Zarnowitz Regression — forecast unbiasedness test
    2. Diebold-Mariano Test (1995) — pairwise forecast comparison
    3. Model Confidence Set (Hansen, Lunde, Nason, 2011) — multiple comparison

References:
    - Mincer & Zarnowitz (1969). "The Evaluation of Economic Forecasts"
    - Diebold & Mariano (1995). "Comparing Predictive Accuracy"
    - Hansen, Lunde, Nason (2011). "The Model Confidence Set"
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


def mincer_zarnowitz(
    realized: np.ndarray, forecast: np.ndarray
) -> Dict:
    """
    Mincer-Zarnowitz regression for forecast unbiasedness.
    
        σ²_t = a + b · ĥ_t + ε_t
    
    Test H₀: a = 0, b = 1 (jointly) — if not rejected, forecast is unbiased.
    
    Returns:
        dict with intercept, slope, R², F-test for joint hypothesis.
    """
    X = add_constant(forecast)
    model = OLS(realized, X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})

    # Joint F-test: H₀: a=0, b=1
    r_matrix = np.eye(2)  # restrictions on both params
    q_vector = np.array([0.0, 1.0])  # a=0, b=1
    f_test = model.f_test(r_matrix)

    return {
        "intercept": model.params[0],
        "slope": model.params[1],
        "intercept_se": model.bse[0],
        "slope_se": model.bse[1],
        "intercept_pval": model.pvalues[0],
        "slope_pval": model.pvalues[1],
        "r_squared": model.rsquared,
        "f_statistic": float(f_test.fvalue),
        "f_pvalue": float(f_test.pvalue),
        "n_obs": model.nobs,
    }


def _newey_west_variance(d: np.ndarray, max_lags: int = 10) -> float:
    """
    Newey-West HAC estimator for the long-run variance of d_t.
    
    LRV = γ_0 + 2·Σ_{k=1}^{L} (1 - k/(L+1)) · γ_k
    
    where γ_k = (1/T)·Σ_t (d_t - d̄)(d_{t-k} - d̄)
    """
    n = len(d)
    d_demeaned = d - np.mean(d)

    gamma_0 = np.mean(d_demeaned ** 2)
    lrv = gamma_0

    for k in range(1, max_lags + 1):
        weight = 1 - k / (max_lags + 1)  # Bartlett kernel
        gamma_k = np.mean(d_demeaned[k:] * d_demeaned[:-k])
        lrv += 2 * weight * gamma_k

    return max(lrv, 1e-20)  # floor for numerical stability


def diebold_mariano(
    realized: np.ndarray,
    forecast_a: np.ndarray,
    forecast_b: np.ndarray,
    loss_fn: str = "QLIKE",
    max_lags: int = 10,
) -> Dict:
    """
    Diebold-Mariano test for equal predictive accuracy.
    
    H₀: E[d_t] = 0 where d_t = L(σ², ĥ_A) - L(σ², ĥ_B)
    
    DM = d̄ / √(LRV(d) / T)  →  N(0,1) under H₀
    
    A negative DM statistic means model A has lower loss (is better).
    
    Args:
        realized: Realized variance proxy
        forecast_a: Forecasts from model A
        forecast_b: Forecasts from model B
        loss_fn: Loss function to use ("MSE", "QLIKE", "MAE")
        max_lags: Lags for Newey-West HAC estimator
    
    Returns:
        dict with DM statistic, p-value, and interpretation.
    """
    from research.forecasting.loss_functions import LOSS_FUNCTIONS

    loss = LOSS_FUNCTIONS[loss_fn]
    loss_a = loss(realized, forecast_a)
    loss_b = loss(realized, forecast_b)
    d = loss_a - loss_b

    d_bar = np.mean(d)
    n = len(d)
    lrv = _newey_west_variance(d, max_lags)
    dm_stat = d_bar / np.sqrt(lrv / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return {
        "dm_statistic": dm_stat,
        "p_value": p_value,
        "mean_loss_diff": d_bar,
        "model_a_better": d_bar < 0,
        "significant": p_value < 0.05,
        "loss_function": loss_fn,
    }


def model_confidence_set(
    realized: np.ndarray,
    forecasts: Dict[str, np.ndarray],
    loss_fn: str = "QLIKE",
    alpha: float = 0.10,
    n_bootstrap: int = 5000,
    max_lags: int = 10,
) -> Dict:
    """
    Model Confidence Set (Hansen, Lunde, Nason, 2011).
    
    Iteratively eliminates the worst-performing model until the null
    hypothesis of equal predictive ability cannot be rejected at level α.
    
    The surviving set contains models that are statistically
    indistinguishable from the best.
    
    Uses the T_max statistic with block bootstrap.
    
    Args:
        realized: Realized variance proxy
        forecasts: Dict of {model_name: forecast_array}
        loss_fn: Loss function
        alpha: Significance level for elimination
        n_bootstrap: Number of bootstrap replications
    
    Returns:
        dict with:
            - included: list of models in the MCS
            - eliminated: list of (model, p-value) eliminated
            - elimination_order: full ordering
    """
    from research.forecasting.loss_functions import LOSS_FUNCTIONS

    loss = LOSS_FUNCTIONS[loss_fn]

    # Compute loss series for each model
    model_names = list(forecasts.keys())
    losses = {
        name: loss(realized, forecasts[name]) for name in model_names
    }

    remaining = list(model_names)
    eliminated = []

    while len(remaining) > 1:
        n_models = len(remaining)
        n_obs = len(realized)

        # Compute pairwise loss differentials
        d_matrix = {}
        for i, m_i in enumerate(remaining):
            for j, m_j in enumerate(remaining):
                if i < j:
                    d_matrix[(m_i, m_j)] = losses[m_i] - losses[m_j]

        # Compute T_max statistic
        # For each model, compute t-statistic of average loss vs grand mean
        mean_losses = {m: np.mean(losses[m]) for m in remaining}
        grand_mean = np.mean([mean_losses[m] for m in remaining])

        t_stats = {}
        for m in remaining:
            d_bar = mean_losses[m] - grand_mean
            d_series = losses[m] - np.mean(
                np.column_stack([losses[other] for other in remaining]), axis=1
            )
            lrv = _newey_west_variance(d_series, max_lags)
            t_stats[m] = d_bar / np.sqrt(max(lrv / n_obs, 1e-20))

        t_max_obs = max(t_stats.values())
        worst_model = max(t_stats, key=t_stats.get)

        # Block bootstrap for p-value
        block_size = max(int(np.sqrt(n_obs)), 1)
        n_blocks = n_obs // block_size + 1
        boot_count = 0

        for _ in range(n_bootstrap):
            # Generate block bootstrap indices
            block_starts = np.random.randint(0, n_obs - block_size + 1, size=n_blocks)
            boot_indices = np.concatenate(
                [np.arange(s, s + block_size) for s in block_starts]
            )[:n_obs]

            # Recompute T_max on bootstrap sample
            boot_means = {m: np.mean(losses[m][boot_indices]) for m in remaining}
            boot_grand = np.mean([boot_means[m] for m in remaining])

            boot_t = {}
            for m in remaining:
                d_boot = losses[m][boot_indices] - np.mean(
                    np.column_stack([losses[other][boot_indices] for other in remaining]),
                    axis=1,
                )
                lrv_boot = _newey_west_variance(d_boot, max(max_lags // 2, 1))
                centered_mean = boot_means[m] - boot_grand - (mean_losses[m] - grand_mean)
                boot_t[m] = centered_mean / np.sqrt(max(lrv_boot / n_obs, 1e-20))

            boot_t_max = max(boot_t.values())
            if boot_t_max >= t_max_obs:
                boot_count += 1

        p_value = boot_count / n_bootstrap

        if p_value < alpha:
            eliminated.append((worst_model, p_value))
            remaining.remove(worst_model)
        else:
            break

    return {
        "included": remaining,
        "eliminated": eliminated,
        "n_models_tested": len(model_names),
        "alpha": alpha,
        "loss_function": loss_fn,
    }


def full_comparison(
    realized: np.ndarray,
    forecasts: Dict[str, np.ndarray],
    loss_fn: str = "QLIKE",
) -> Dict:
    """
    Run complete forecast comparison suite:
        1. Loss values for each model
        2. Mincer-Zarnowitz for each model
        3. Pairwise Diebold-Mariano tests
        4. Model Confidence Set
    """
    from research.forecasting.loss_functions import compute_all_losses

    # 1. Loss values
    loss_table = {}
    for name, fcast in forecasts.items():
        loss_table[name] = compute_all_losses(realized, fcast)

    # 2. MZ regressions
    mz_table = {}
    for name, fcast in forecasts.items():
        mz_table[name] = mincer_zarnowitz(realized, fcast)

    # 3. Pairwise DM tests
    model_names = list(forecasts.keys())
    dm_table = {}
    for i, m_a in enumerate(model_names):
        for j, m_b in enumerate(model_names):
            if i < j:
                dm_table[(m_a, m_b)] = diebold_mariano(
                    realized, forecasts[m_a], forecasts[m_b], loss_fn
                )

    # 4. MCS
    mcs_result = model_confidence_set(
        realized, forecasts, loss_fn, alpha=0.10, n_bootstrap=2000
    )

    return {
        "losses": pd.DataFrame(loss_table).T,
        "mincer_zarnowitz": mz_table,
        "diebold_mariano": dm_table,
        "model_confidence_set": mcs_result,
    }
