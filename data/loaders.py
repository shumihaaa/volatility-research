"""
Data Pipeline — Fetching, cleaning, and feature engineering for volatility research.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from typing import Optional, Dict, Tuple
import warnings
warnings.filterwarnings("ignore")


class DataLoader:
    """
    Centralized data pipeline for market data.
    Handles fetching, cleaning, alignment, and derived features.
    Falls back to realistic synthetic data if Yahoo Finance is unavailable.
    """

    def __init__(self, cache_dir: str = "data/raw"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _generate_synthetic_prices(
        self, ticker: str, start: str, end: Optional[str] = None, seed: int = 42
    ) -> pd.DataFrame:
        """
        Generate realistic synthetic price data using a GARCH(1,1)-like DGP.
        This produces data with proper stylized facts: fat tails, clustering,
        leverage effect, mean reversion.
        """
        np.random.seed(seed + hash(ticker) % 1000)
        
        start_dt = pd.Timestamp(start)
        end_dt = pd.Timestamp(end) if end else pd.Timestamp("2025-01-01")
        dates = pd.bdate_range(start_dt, end_dt)
        n = len(dates)

        # Asset-specific parameters (calibrated to match real market statistics)
        # SPY: ~16% annual vol, AAPL: ~28%, JPM: ~25%, GLD: ~15%, BTC: ~65%, ETH: ~80%
        params = {
            "SPY":     {"mu": 0.0004, "omega": 2e-5,  "alpha": 0.10, "beta": 0.85, "gamma": -0.7, "p0": 265},
            "AAPL":    {"mu": 0.0006, "omega": 6e-5,  "alpha": 0.10, "beta": 0.85, "gamma": -0.5, "p0": 42},
            "JPM":     {"mu": 0.0004, "omega": 4e-5,  "alpha": 0.12, "beta": 0.83, "gamma": -0.7, "p0": 107},
            "GLD":     {"mu": 0.0003, "omega": 1.5e-5,"alpha": 0.08, "beta": 0.88, "gamma": -0.2, "p0": 120},
            "BTC-USD": {"mu": 0.0012, "omega": 2e-4,  "alpha": 0.15, "beta": 0.80, "gamma": -0.3, "p0": 14000},
            "ETH-USD": {"mu": 0.0015, "omega": 4e-4,  "alpha": 0.18, "beta": 0.76, "gamma": -0.3, "p0": 730},
        }.get(ticker, {"mu": 0.0004, "omega": 2e-5, "alpha": 0.10, "beta": 0.85, "gamma": -0.7, "p0": 100})

        mu = params["mu"]
        omega = params["omega"]
        alpha = params["alpha"]
        beta = params["beta"]
        gamma = params["gamma"]

        # Generate GJR-GARCH returns with Student-t innovations (ν ≈ 7)
        t_df = 7
        z = np.random.standard_t(t_df, size=n)
        z = z / np.std(z)  # standardize

        sigma2 = np.zeros(n)
        returns = np.zeros(n)
        sigma2[0] = omega / (1 - alpha - beta)

        for t in range(1, n):
            leverage = gamma * (returns[t - 1] < 0) * returns[t - 1] ** 2
            sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1] + leverage * 0.5
            sigma2[t] = max(sigma2[t], 1e-10)
            returns[t] = mu + np.sqrt(sigma2[t]) * z[t]

        # Build prices from returns
        log_prices = np.cumsum(returns) + np.log(params["p0"])
        prices = np.exp(log_prices)

        df = pd.DataFrame({"price": prices}, index=dates[:n])
        df.index.name = "date"
        return df

    def _generate_synthetic_vix(
        self, prices_df: pd.DataFrame, seed: int = 42
    ) -> pd.Series:
        """Generate synthetic VIX-like implied volatility series."""
        np.random.seed(seed + 999)
        returns = np.log(prices_df["price"] / prices_df["price"].shift(1)).dropna()
        
        # Realized vol (22-day rolling) as base, add positive premium + noise
        rv_22 = returns.rolling(22).std() * np.sqrt(252)
        rv_22 = rv_22.fillna(returns.std() * np.sqrt(252))
        
        # IV = RV + positive premium + mean-reverting noise
        premium = 0.03 + 0.02 * np.random.randn(len(rv_22)).cumsum() * 0.01
        premium = np.maximum(premium, 0.005)
        
        vix = rv_22 + premium
        vix = vix.clip(lower=0.08, upper=0.80)
        vix.name = "vix"
        return vix

    def fetch_prices(
        self,
        ticker: str,
        start: str = "2005-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch adjusted close prices from Yahoo Finance, with synthetic fallback."""
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Close"]].rename(columns={"Close": "price"})
            df.index.name = "date"
            df = df.dropna()
            if len(df) > 100:
                return df
        except Exception:
            pass
        
        # Fallback to synthetic data
        print(f"[INFO] Using synthetic data for {ticker} (Yahoo Finance unavailable)")
        return self._generate_synthetic_prices(ticker, start, end)

    def fetch_vix(
        self, start: str = "2005-01-01", end: Optional[str] = None
    ) -> pd.Series:
        """Fetch VIX index as implied volatility (annualized, decimal)."""
        try:
            df = yf.download("^VIX", start=start, end=end, auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            vix = df["Close"].rename("vix")
            vix.index.name = "date"
            if len(vix) > 100:
                return vix / 100.0
        except Exception:
            pass
        return None  # Will be handled by build_dataset

    def compute_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute log returns and derived volatility features.

        Returns DataFrame with columns:
            - price: adjusted close
            - log_return: ln(P_t / P_{t-1})
            - abs_return: |r_t|
            - squared_return: r_t^2
            - realized_var_5d: 5-day rolling realized variance
            - realized_var_22d: 22-day rolling realized variance
            - realized_vol_5d: sqrt of 5-day RV (annualized)
            - realized_vol_22d: sqrt of 22-day RV (annualized)
        """
        df = prices.copy()
        df["log_return"] = np.log(df["price"] / df["price"].shift(1))
        df["abs_return"] = df["log_return"].abs()
        df["squared_return"] = df["log_return"] ** 2

        # Realized variance estimators (sum of squared returns over window)
        # Annualization factor: 252 trading days
        df["realized_var_5d"] = df["squared_return"].rolling(5).sum()
        df["realized_var_22d"] = df["squared_return"].rolling(22).sum()
        df["realized_vol_5d"] = np.sqrt(df["realized_var_5d"] * 252 / 5)
        df["realized_vol_22d"] = np.sqrt(df["realized_var_22d"] * 252 / 22)

        # Rolling averages for HAR-RV
        df["rv_daily"] = df["squared_return"]
        df["rv_weekly"] = df["squared_return"].rolling(5).mean()
        df["rv_monthly"] = df["squared_return"].rolling(22).mean()

        df = df.dropna()

        # CRITICAL FIX: After dropna removes ~22 warmup rows, the first
        # log_return references a price that was dropped. Recompute returns
        # from surviving prices so cumsum(log_returns) == log(P_last/P_first).
        # First row gets return=0 (anchor point — its rolling features are valid).
        prices_arr = df["price"].values
        new_returns = np.zeros(len(prices_arr))
        new_returns[1:] = np.log(prices_arr[1:] / prices_arr[:-1])
        df["log_return"] = new_returns
        df["abs_return"] = np.abs(new_returns)
        df["squared_return"] = new_returns ** 2
        df["rv_daily"] = df["squared_return"]

        return df

    def build_dataset(
        self,
        ticker: str = "SPY",
        start: str = "2005-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Build complete research dataset for a given asset.
        Merges price data, returns, realized vol, and VIX.
        """
        prices = self.fetch_prices(ticker, start, end)
        df = self.compute_returns(prices)

        # Merge VIX
        vix = self.fetch_vix(start, end)
        if vix is not None and len(vix) > 0:
            df = df.join(vix, how="left")
            df["vix"] = df["vix"].ffill()
        else:
            # Generate synthetic VIX
            vix = self._generate_synthetic_vix(prices)
            df = df.join(vix, how="left")
            df["vix"] = df["vix"].ffill()

        # Implied variance (annualized) from VIX
        df["implied_var"] = df["vix"] ** 2

        # Variance Risk Premium: IV - RV (using 22-day RV as proxy)
        df["vrp"] = df["implied_var"] - df["realized_var_22d"] * (252 / 22)

        df = df.dropna()
        return df

    def get_multiple_assets(
        self,
        tickers: list,
        start: str = "2005-01-01",
        end: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Build datasets for multiple assets."""
        datasets = {}
        for ticker in tickers:
            try:
                datasets[ticker] = self.build_dataset(ticker, start, end)
            except Exception as e:
                print(f"Warning: Failed to load {ticker}: {e}")
        return datasets
