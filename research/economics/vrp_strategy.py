"""
Variance Risk Premium (VRP) Strategy.

VRP = IV^2 - E[RV^2] is persistently positive in equity markets,
meaning options are systematically overpriced relative to realized vol.

Strategy:
    - When VRP is high (options expensive) -> sell volatility
    - When VRP is low/negative -> buy volatility or stay flat
    - Better vol forecasts -> better VRP estimation -> better timing

Reference:
    Bollerslev, Tauchen, Zhou (2009). "Expected Stock Returns and
    Variance Risk Premia." RFS.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def _log_to_simple(log_returns: np.ndarray) -> np.ndarray:
    return np.exp(log_returns) - 1


class VRPStrategy:
    def __init__(self, annual_trading_days: int = 252):
        self.atd = annual_trading_days

    def compute_vrp(self, implied_var: np.ndarray, forecast_rv: np.ndarray) -> np.ndarray:
        """VRP_t = IV^2_t - E_t[RV^2_{t+1}] (both annualized)."""
        forecast_rv_ann = forecast_rv * self.atd
        return implied_var - forecast_rv_ann

    def run(
        self,
        log_returns: np.ndarray,
        implied_var: np.ndarray,
        forecast_rv: np.ndarray,
        dates: Optional[np.ndarray] = None,
        threshold_percentile: float = 50.0,
    ) -> Dict:
        simple_returns = _log_to_simple(log_returns)
        vrp = self.compute_vrp(implied_var, forecast_rv)

        n = len(vrp)
        signals = np.zeros(n)
        for t in range(50, n):
            threshold = np.percentile(vrp[:t], threshold_percentile)
            signals[t] = 1.0 if vrp[t] > threshold else -1.0

        strat_returns = signals * simple_returns
        valid = signals != 0
        strat_clean = strat_returns[valid]
        bh_clean = simple_returns[valid]

        return {
            "vrp": vrp,
            "signals": signals,
            "strategy_returns": strat_returns,
            "benchmark_returns": simple_returns,
            "equity_strategy": np.cumprod(1 + strat_returns),
            "equity_benchmark": np.cumprod(1 + simple_returns),
            "metrics_strategy": self._metrics(strat_clean, "VRP Strategy"),
            "metrics_benchmark": self._metrics(bh_clean, "Buy-and-Hold"),
            "dates": dates,
            "pct_long": np.mean(signals[valid] > 0) * 100,
            "pct_short": np.mean(signals[valid] < 0) * 100,
        }

    def _metrics(self, returns: np.ndarray, name: str) -> Dict:
        ann_ret = np.mean(returns) * self.atd
        ann_vol = np.std(returns, ddof=1) * np.sqrt(self.atd)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        equity = np.cumprod(1 + returns)
        rolling_max = np.maximum.accumulate(equity)
        max_dd = np.min(equity / rolling_max - 1)
        return {
            "name": name,
            "annualized_return": ann_ret,
            "annualized_vol": ann_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
        }

    def compare_models(
        self,
        log_returns: np.ndarray,
        implied_var: np.ndarray,
        forecasts: Dict[str, np.ndarray],
        dates: Optional[np.ndarray] = None,
    ) -> Dict:
        results = {}
        for name, fcast in forecasts.items():
            results[name] = self.run(log_returns, implied_var, fcast, dates)

        rows = []
        bh = results[list(results.keys())[0]]["metrics_benchmark"]
        rows.append(bh)
        for name, res in results.items():
            m = res["metrics_strategy"]
            m["name"] = f"VRP ({name})"
            rows.append(m)

        return {
            "model_results": results,
            "comparison_table": pd.DataFrame(rows).set_index("name"),
        }
