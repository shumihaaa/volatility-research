"""
Volatility Targeting Strategy — Economic significance of vol forecasts.

The core idea: scale position size inversely proportional to expected volatility.
    w_t = σ_target / σ_forecast_t

If your vol forecast is accurate, this:
    - Reduces exposure during high-vol periods (crisis protection)
    - Increases exposure during low-vol periods (return enhancement)
    - Produces more stable realized portfolio volatility

Reference:
    Moreira & Muir (2017). "Volatility-Managed Portfolios." JoF.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def _log_to_simple(log_returns: np.ndarray) -> np.ndarray:
    """Convert log returns to simple returns: R_t = exp(r_t) - 1."""
    return np.exp(log_returns) - 1


class VolTargetingStrategy:
    """
    Volatility targeting: scale exposure to maintain constant portfolio vol.
    """

    def __init__(
        self,
        target_vol: float = 0.15,
        max_leverage: float = 2.0,
        annual_trading_days: int = 252,
    ):
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.atd = annual_trading_days

    def run(
        self,
        log_returns: np.ndarray,
        vol_forecast: np.ndarray,
        dates: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Run volatility targeting strategy.

        Args:
            log_returns: Log returns r_t = ln(P_t/P_{t-1}) for OOS period
            vol_forecast: Predicted daily variance for each period
            dates: Corresponding dates
        """
        # Convert log returns to simple returns for portfolio math
        # cumprod(1 + R) only works with simple returns, not log returns
        simple_returns = _log_to_simple(log_returns)

        # Convert variance forecast to annualized vol
        daily_vol_forecast = np.sqrt(np.maximum(vol_forecast, 1e-10))
        annual_vol_forecast = daily_vol_forecast * np.sqrt(self.atd)

        # Position weights: target / forecast
        weights = self.target_vol / annual_vol_forecast
        weights = np.clip(weights, 0, self.max_leverage)

        # Portfolio simple returns: w_t * R_t
        port_returns = weights * simple_returns
        bh_returns = simple_returns

        # Equity curves
        equity_managed = np.cumprod(1 + port_returns)
        equity_bh = np.cumprod(1 + bh_returns)

        metrics_managed = self._compute_metrics(port_returns, "Vol-Targeted")
        metrics_bh = self._compute_metrics(bh_returns, "Buy-and-Hold")

        return {
            "portfolio_returns": port_returns,
            "benchmark_returns": bh_returns,
            "weights": weights,
            "equity_managed": equity_managed,
            "equity_benchmark": equity_bh,
            "metrics_managed": metrics_managed,
            "metrics_benchmark": metrics_bh,
            "dates": dates,
            "daily_vol_forecast": daily_vol_forecast,
        }

    def _compute_metrics(self, returns: np.ndarray, name: str) -> Dict:
        n = len(returns)
        ann_return = np.mean(returns) * self.atd
        ann_vol = np.std(returns, ddof=1) * np.sqrt(self.atd)
        sharpe = ann_return / ann_vol if ann_vol > 0 else 0

        downside = returns[returns < 0]
        downside_vol = np.std(downside, ddof=1) * np.sqrt(self.atd) if len(downside) > 1 else ann_vol
        sortino = ann_return / downside_vol if downside_vol > 0 else 0

        equity = np.cumprod(1 + returns)
        rolling_max = np.maximum.accumulate(equity)
        max_dd = np.min(equity / rolling_max - 1)
        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

        return {
            "name": name,
            "annualized_return": ann_return,
            "annualized_vol": ann_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "calmar_ratio": calmar,
            "skewness": float(pd.Series(returns).skew()),
            "kurtosis": float(pd.Series(returns).kurtosis()),
            "n_observations": n,
        }

    def compare_models(
        self,
        log_returns: np.ndarray,
        forecasts: Dict[str, np.ndarray],
        dates: Optional[np.ndarray] = None,
    ) -> Dict:
        results = {}
        for name, fcast in forecasts.items():
            results[name] = self.run(log_returns, fcast, dates)

        rows = []
        bh = results[list(results.keys())[0]]["metrics_benchmark"]
        rows.append(bh)
        for name, res in results.items():
            metrics = res["metrics_managed"]
            metrics["name"] = f"VolTarget ({name})"
            rows.append(metrics)

        return {
            "model_results": results,
            "comparison_table": pd.DataFrame(rows).set_index("name"),
        }
