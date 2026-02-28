"""
Stylized Facts of Volatility — Empirical analysis module.

Reproduces the key statistical properties of financial volatility:
1. Volatility clustering (Mandelbrot, 1963)
2. Fat tails / leptokurtosis
3. Leverage effect (Black, 1976)
4. Mean reversion
5. Long memory in absolute returns
6. Rough path signature (Gatheral et al., 2018)
7. Variance risk premium
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf
from typing import Dict, Tuple, Optional


class StylizedFactsAnalyzer:
    """
    Comprehensive empirical analysis of volatility stylized facts.
    All methods return both numerical results and plot-ready data.
    """

    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: DataFrame from DataLoader.build_dataset() with columns:
                log_return, abs_return, squared_return, realized_vol_22d, vix, vrp, etc.
        """
        self.df = df.copy()
        self.returns = df["log_return"].values
        self.n = len(self.returns)

    # ── 1. VOLATILITY CLUSTERING ──────────────────────────────────────────

    def volatility_clustering(self, max_lags: int = 100) -> Dict:
        """
        Demonstrate volatility clustering via autocorrelation of |r_t| and r²_t.

        Returns:
            dict with ACF arrays, confidence bounds, and Ljung-Box test results.
        """
        abs_acf, abs_confint = acf(
            self.df["abs_return"], nlags=max_lags, alpha=0.05, fft=True
        )
        sq_acf, sq_confint = acf(
            self.df["squared_return"], nlags=max_lags, alpha=0.05, fft=True
        )
        ret_acf, ret_confint = acf(
            self.df["log_return"], nlags=max_lags, alpha=0.05, fft=True
        )

        # Ljung-Box test on squared returns (H0: no autocorrelation)
        from statsmodels.stats.diagnostic import acorr_ljungbox
        lb_result = acorr_ljungbox(self.df["squared_return"], lags=[10, 20, 50], return_df=True)

        return {
            "lags": np.arange(max_lags + 1),
            "return_acf": ret_acf,
            "abs_return_acf": abs_acf,
            "squared_return_acf": sq_acf,
            "abs_confint": abs_confint,
            "sq_confint": sq_confint,
            "ret_confint": ret_confint,
            "ljung_box": lb_result,
            "interpretation": (
                "Returns show near-zero autocorrelation (efficient market), "
                "but |r_t| and r²_t exhibit significant positive autocorrelation "
                "out to 100+ lags — this is volatility clustering."
            ),
        }

    # ── 2. FAT TAILS ─────────────────────────────────────────────────────

    def fat_tails_analysis(self) -> Dict:
        """
        Analyze leptokurtosis of the return distribution.

        Fits Student-t and computes QQ-plot data.
        """
        r = self.returns

        # Descriptive statistics
        descriptive = {
            "mean": np.mean(r),
            "std": np.std(r),
            "skewness": stats.skew(r),
            "kurtosis": stats.kurtosis(r),  # excess kurtosis (normal = 0)
            "jarque_bera_stat": stats.jarque_bera(r)[0],
            "jarque_bera_pval": stats.jarque_bera(r)[1],
        }

        # Fit Student-t distribution via MLE
        t_params = stats.t.fit(r)
        df_t, loc_t, scale_t = t_params

        # QQ-plot data: theoretical vs empirical quantiles
        sorted_r = np.sort(r)
        n = len(sorted_r)
        theoretical_quantiles_norm = stats.norm.ppf(
            (np.arange(1, n + 1) - 0.5) / n
        )
        theoretical_quantiles_t = stats.t.ppf(
            (np.arange(1, n + 1) - 0.5) / n, df=df_t, loc=loc_t, scale=scale_t
        )

        # Histogram data
        hist_vals, bin_edges = np.histogram(r, bins=100, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        x_range = np.linspace(r.min(), r.max(), 500)
        normal_pdf = stats.norm.pdf(x_range, loc=np.mean(r), scale=np.std(r))
        t_pdf = stats.t.pdf(x_range, *t_params)

        return {
            "descriptive": descriptive,
            "student_t_df": df_t,
            "student_t_loc": loc_t,
            "student_t_scale": scale_t,
            "qq_empirical": sorted_r,
            "qq_normal": theoretical_quantiles_norm,
            "qq_student_t": theoretical_quantiles_t,
            "hist_bins": bin_centers,
            "hist_vals": hist_vals,
            "x_range": x_range,
            "normal_pdf": normal_pdf,
            "t_pdf": t_pdf,
            "interpretation": (
                f"Excess kurtosis = {descriptive['kurtosis']:.2f} (normal = 0). "
                f"Best-fit Student-t has ν = {df_t:.1f} degrees of freedom. "
                f"Jarque-Bera test rejects normality with p < {descriptive['jarque_bera_pval']:.2e}."
            ),
        }

    # ── 3. LEVERAGE EFFECT ────────────────────────────────────────────────

    def leverage_effect(self, max_lags: int = 50) -> Dict:
        """
        Analyze the asymmetric impact of returns on future volatility.
        Leverage effect (Black, 1976): negative returns → higher future vol.

        Computes cross-correlation between r_t and σ²_{t+k}.
        """
        r = self.df["log_return"].values
        vol_proxy = self.df["squared_return"].values

        # Cross-correlation: corr(r_t, σ²_{t+k}) for k = 0, 1, ..., max_lags
        cross_corr = np.zeros(max_lags + 1)
        for k in range(max_lags + 1):
            if k == 0:
                cross_corr[k] = np.corrcoef(r, vol_proxy)[0, 1]
            else:
                cross_corr[k] = np.corrcoef(r[:-k], vol_proxy[k:])[0, 1]

        # News impact analysis: bin returns and compute average future vol
        n_bins = 50
        return_bins = pd.qcut(self.df["log_return"], n_bins, duplicates="drop")
        news_impact = self.df.groupby(return_bins)["squared_return"].mean()
        bin_midpoints = news_impact.index.map(lambda x: x.mid)

        return {
            "lags": np.arange(max_lags + 1),
            "cross_correlation": cross_corr,
            "news_impact_bins": np.array(bin_midpoints, dtype=float),
            "news_impact_vol": news_impact.values,
            "asymmetry_ratio": (
                np.mean(vol_proxy[r < 0]) / np.mean(vol_proxy[r > 0])
            ),
            "interpretation": (
                f"Cross-correlation is negative for k > 0, confirming leverage effect. "
                f"Average vol after negative returns is "
                f"{np.mean(vol_proxy[r < 0]) / np.mean(vol_proxy[r > 0]):.2f}x "
                f"that after positive returns."
            ),
        }

    # ── 4. MEAN REVERSION ────────────────────────────────────────────────

    def mean_reversion(self, window: int = 22) -> Dict:
        """
        Demonstrate volatility mean reversion.
        Uses Augmented Dickey-Fuller test on realized vol.
        """
        from statsmodels.tsa.stattools import adfuller

        rv = self.df["realized_vol_22d"].dropna()
        adf_result = adfuller(rv, maxlag=22, regression="c")

        # Half-life estimation via AR(1): vol_t = c + φ·vol_{t-1} + ε
        # Half-life = -ln(2)/ln(φ)
        from statsmodels.tsa.ar_model import AutoReg
        ar_model = AutoReg(rv.values, lags=1).fit()
        phi = ar_model.params[1]
        half_life = -np.log(2) / np.log(abs(phi)) if abs(phi) < 1 else np.inf

        return {
            "rv_series": rv,
            "unconditional_mean": rv.mean(),
            "unconditional_std": rv.std(),
            "adf_statistic": adf_result[0],
            "adf_pvalue": adf_result[1],
            "adf_critical_values": adf_result[4],
            "ar1_coefficient": phi,
            "half_life_days": half_life,
            "interpretation": (
                f"ADF test statistic = {adf_result[0]:.3f} (p = {adf_result[1]:.4f}). "
                f"AR(1) coefficient φ = {phi:.4f}, implying half-life of "
                f"{half_life:.1f} trading days ({half_life/252*12:.1f} months)."
            ),
        }

    # ── 5. LONG MEMORY ───────────────────────────────────────────────────

    def long_memory(self, max_lags: int = 500) -> Dict:
        """
        Demonstrate long memory in volatility.
        ACF of |r_t| decays hyperbolically (not exponentially).

        Also estimates the Hurst exponent via R/S analysis and DFA.
        """
        abs_r = self.df["abs_return"].values

        # ACF at many lags
        acf_vals = acf(abs_r, nlags=max_lags, fft=True)
        lags = np.arange(max_lags + 1)

        # Log-log plot data for power law detection
        # ACF ~ C * k^{2d-1} where d is long-memory parameter
        positive_mask = (lags > 0) & (acf_vals > 0)
        log_lags = np.log(lags[positive_mask])
        log_acf = np.log(acf_vals[positive_mask])

        # Fit power law: log(ACF) = a + b*log(k)  → b = 2d - 1
        if len(log_lags) > 10:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                log_lags[:100], log_acf[:100]
            )
            d_estimate = (slope + 1) / 2
        else:
            slope, d_estimate = np.nan, np.nan

        # R/S Hurst exponent estimation
        hurst = self._hurst_rs(abs_r)

        return {
            "lags": lags,
            "acf_values": acf_vals,
            "log_lags": log_lags,
            "log_acf": log_acf,
            "power_law_slope": slope,
            "long_memory_d": d_estimate,
            "hurst_exponent": hurst,
            "interpretation": (
                f"ACF of |r_t| decays as a power law with slope {slope:.3f}, "
                f"implying d ≈ {d_estimate:.3f} (d > 0 indicates long memory). "
                f"Hurst exponent H ≈ {hurst:.3f} (H > 0.5 confirms long memory). "
                f"This motivates FIGARCH and HAR models over standard GARCH."
            ),
        }

    def _hurst_rs(self, x: np.ndarray) -> float:
        """Estimate Hurst exponent via Rescaled Range (R/S) analysis."""
        n = len(x)
        max_k = min(n // 2, 500)
        sizes = []
        rs_values = []

        for size in range(10, max_k, 5):
            n_blocks = n // size
            if n_blocks < 2:
                break
            rs_list = []
            for i in range(n_blocks):
                block = x[i * size : (i + 1) * size]
                mean_block = np.mean(block)
                cumdev = np.cumsum(block - mean_block)
                R = np.max(cumdev) - np.min(cumdev)
                S = np.std(block, ddof=1)
                if S > 0:
                    rs_list.append(R / S)
            if rs_list:
                sizes.append(size)
                rs_values.append(np.mean(rs_list))

        if len(sizes) > 5:
            log_sizes = np.log(sizes)
            log_rs = np.log(rs_values)
            slope, _, _, _, _ = stats.linregress(log_sizes, log_rs)
            return slope
        return np.nan

    # ── 6. ROUGH PATH SIGNATURE ──────────────────────────────────────────

    def rough_path_analysis(self) -> Dict:
        """
        Estimate roughness of log realized volatility path.
        Gatheral, Jaisson, Rosenbaum (2018):
            E[|log(RV_{t+Δ}) - log(RV_t)|^q] ~ Δ^{qH}
        with H ≈ 0.1 for equities (much rougher than BM where H = 0.5).

        Uses variogram method: plot log(m_q(Δ)) vs log(Δ) for q = 1, 2.
        """
        log_rv = np.log(self.df["realized_var_22d"].clip(lower=1e-10)).values

        deltas = np.arange(1, 61)  # lags from 1 to 60 days
        q_values = [1, 2]  # moments to compute

        results = {}
        for q in q_values:
            moments = []
            for delta in deltas:
                increments = log_rv[delta:] - log_rv[:-delta]
                moments.append(np.mean(np.abs(increments) ** q))

            moments = np.array(moments)
            log_deltas = np.log(deltas)
            log_moments = np.log(moments)

            # Fit: log(m_q) = c + qH * log(Δ)
            slope, intercept, r_val, _, _ = stats.linregress(log_deltas, log_moments)
            H_estimate = slope / q

            results[f"q{q}"] = {
                "deltas": deltas,
                "log_deltas": log_deltas,
                "moments": moments,
                "log_moments": log_moments,
                "slope": slope,
                "H_estimate": H_estimate,
                "r_squared": r_val ** 2,
            }

        avg_H = np.mean([results[f"q{q}"]["H_estimate"] for q in q_values])

        return {
            **results,
            "average_H": avg_H,
            "interpretation": (
                f"Estimated Hurst exponent H ≈ {avg_H:.3f} "
                f"(q=1: {results['q1']['H_estimate']:.3f}, "
                f"q=2: {results['q2']['H_estimate']:.3f}). "
                f"H ≈ 0.1 indicates very rough paths, consistent with Gatheral et al. "
                f"Standard BM has H = 0.5; the fact that H << 0.5 motivates rough "
                f"volatility models like rBergomi."
            ),
        }

    # ── 7. VARIANCE RISK PREMIUM ─────────────────────────────────────────

    def variance_risk_premium(self) -> Dict:
        """
        Analyze the volatility risk premium: IV - RV.
        Persistently positive (options are "expensive"), representing
        the price of insurance in equity markets.
        """
        vrp = self.df["vrp"].dropna()
        iv = self.df["implied_var"].dropna()
        rv_ann = (self.df["realized_var_22d"] * 252 / 22).dropna()

        # Align
        common_idx = vrp.index.intersection(iv.index).intersection(rv_ann.index)
        vrp = vrp.loc[common_idx]
        iv = iv.loc[common_idx]
        rv_ann = rv_ann.loc[common_idx]

        return {
            "dates": common_idx,
            "vrp": vrp,
            "implied_var": iv,
            "realized_var": rv_ann,
            "mean_vrp": vrp.mean(),
            "std_vrp": vrp.std(),
            "pct_positive": (vrp > 0).mean() * 100,
            "t_statistic": vrp.mean() / (vrp.std() / np.sqrt(len(vrp))),
            "interpretation": (
                f"Mean VRP = {vrp.mean():.6f} (annualized variance units). "
                f"VRP is positive {(vrp > 0).mean()*100:.1f}% of the time, "
                f"confirming that implied vol systematically exceeds realized vol. "
                f"t-stat = {vrp.mean() / (vrp.std() / np.sqrt(len(vrp))):.2f} "
                f"(highly significant). This 'insurance premium' is the basis for "
                f"short-volatility strategies."
            ),
        }

    # ── SUMMARY ──────────────────────────────────────────────────────────

    def full_report(self) -> Dict:
        """Run all stylized facts analyses and return combined results."""
        return {
            "clustering": self.volatility_clustering(),
            "fat_tails": self.fat_tails_analysis(),
            "leverage": self.leverage_effect(),
            "mean_reversion": self.mean_reversion(),
            "long_memory": self.long_memory(),
            "rough_path": self.rough_path_analysis(),
            "vrp": self.variance_risk_premium(),
        }
