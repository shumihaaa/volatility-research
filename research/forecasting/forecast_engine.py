"""
Forecast Engine — Rolling/Expanding window out-of-sample evaluation framework.

This is the core evaluation infrastructure. It:
1. Splits data into in-sample and out-of-sample periods
2. Re-estimates models at each step (rolling or expanding window)
3. Collects 1-step-ahead forecasts
4. Evaluates using loss functions and statistical tests

This module ensures NO lookahead bias in evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable
from tqdm import tqdm

from research.models.garch_family import GARCHFamily
from research.models.har_rv import HARRV
from research.models.heston import HestonModel
from research.models.rough_vol import RoughVolModel
from research.models.ml_models import MLPVol, GBTVol
from research.forecasting.loss_functions import LOSS_FUNCTIONS, compute_all_losses
from research.forecasting.statistical_tests import (
    full_comparison,
    mincer_zarnowitz,
    diebold_mariano,
    model_confidence_set,
)


class ForecastEngine:
    """
    Out-of-sample forecasting framework with proper temporal separation.
    
    Supports:
        - Expanding window: re-estimate using all data up to t
        - Rolling window: re-estimate using fixed window ending at t
        - Multiple forecast horizons
        - Automatic model re-estimation
    """

    def __init__(
        self,
        returns: np.ndarray,
        dates: Optional[pd.DatetimeIndex] = None,
        oos_fraction: float = 0.3,
        min_window: int = 500,
        window_type: str = "expanding",
        rolling_window: int = 1000,
        reestimate_every: int = 5,
    ):
        """
        Args:
            returns: Full array of log returns
            dates: Corresponding dates (for plotting)
            oos_fraction: Fraction of data for out-of-sample
            min_window: Minimum in-sample observations
            window_type: "expanding" or "rolling"
            rolling_window: Window size if rolling
            reestimate_every: Re-estimate every N days (speed vs accuracy tradeoff)
        """
        self.returns = returns
        self.dates = dates
        self.n = len(returns)
        self.window_type = window_type
        self.rolling_window = rolling_window
        self.reestimate_every = reestimate_every

        # Train/test split
        self.split_idx = max(int(self.n * (1 - oos_fraction)), min_window)
        self.n_oos = self.n - self.split_idx

        # Storage
        self.forecasts: Dict[str, np.ndarray] = {}
        self.realized: Optional[np.ndarray] = None

    def run(
        self,
        models: Dict[str, dict],
        horizon: int = 1,
        vol_proxy: str = "squared_return",
        show_progress: bool = True,
    ) -> Dict:
        """
        Run out-of-sample forecasting exercise.
        
        Args:
            models: Dict of {name: {"type": "GARCH"|"HAR-RV", **kwargs}}
            horizon: Forecast horizon in days
            vol_proxy: "squared_return" for daily proxy
            show_progress: Show progress bar
        
        Returns:
            Dict with forecasts, realized values, and comparison results
        """
        realized = self.returns[self.split_idx:] ** 2  # squared returns as proxy
        self.realized = realized

        n_oos = len(realized)
        forecasts = {name: np.full(n_oos, np.nan) for name in models}

        iterator = range(n_oos)
        if show_progress:
            iterator = tqdm(iterator, desc="Forecasting", total=n_oos)

        for t in iterator:
            abs_t = self.split_idx + t

            # Determine estimation window
            if self.window_type == "expanding":
                start = 0
            else:
                start = max(0, abs_t - self.rolling_window)

            train_returns = self.returns[start:abs_t]

            # Only re-estimate every N steps for speed
            should_estimate = (t % self.reestimate_every == 0) or (t == 0)

            for name, spec in models.items():
                try:
                    if should_estimate or t == 0:
                        model = self._build_model(spec)
                        model.fit(train_returns)
                        # Cache the model
                        models[name]["_fitted"] = model

                    fitted = models[name].get("_fitted")
                    if fitted is not None:
                        fcast = fitted.forecast(horizon=horizon)
                        forecasts[name][t] = fcast[0] if len(fcast.shape) > 0 else fcast
                except Exception as e:
                    pass  # Keep NaN for failed forecasts

        # Clean up cached models
        for name in models:
            models[name].pop("_fitted", None)

        # Remove NaN observations
        valid = np.all(
            [np.isfinite(forecasts[name]) for name in forecasts], axis=0
        ) & np.isfinite(realized)

        clean_realized = realized[valid]
        clean_forecasts = {name: forecasts[name][valid] for name in forecasts}
        clean_dates = None
        if self.dates is not None:
            oos_dates = self.dates[self.split_idx:]
            clean_dates = oos_dates[valid]

        self.forecasts = clean_forecasts
        self.realized = clean_realized

        # Run full comparison
        comparison = full_comparison(clean_realized, clean_forecasts)

        return {
            "realized": clean_realized,
            "forecasts": clean_forecasts,
            "dates": clean_dates,
            "comparison": comparison,
            "n_oos": len(clean_realized),
            "split_date": self.dates[self.split_idx] if self.dates is not None else self.split_idx,
        }

    def _build_model(self, spec: dict):
        """Build a model instance from specification dict."""
        model_type = spec["type"]
        kwargs = {k: v for k, v in spec.items() if k not in ("type", "_fitted")}

        if model_type in ("GARCH", "EGARCH", "GJR-GARCH", "FIGARCH"):
            return GARCHFamily(model_type=model_type, **kwargs)
        elif model_type == "HAR-RV":
            return HARRV(**kwargs)
        elif model_type == "HAR-RV-J":
            return HARRV(include_jumps=True, **kwargs)
        elif model_type == "Heston":
            return HestonModel()
        elif model_type == "rBergomi":
            return RoughVolModel()
        elif model_type == "MLP":
            return MLPVol(**kwargs)
        elif model_type == "GBT":
            return GBTVol(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def cumulative_loss_plot_data(
        self, loss_fn: str = "QLIKE", baseline: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Compute cumulative loss differentials relative to baseline.
        If no baseline, use the first model.
        """
        loss = LOSS_FUNCTIONS[loss_fn]
        if baseline is None:
            baseline = list(self.forecasts.keys())[0]

        base_loss = loss(self.realized, self.forecasts[baseline])

        data = {}
        for name, fcast in self.forecasts.items():
            model_loss = loss(self.realized, fcast)
            data[name] = np.cumsum(model_loss - base_loss)

        return pd.DataFrame(data)
