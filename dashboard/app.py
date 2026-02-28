"""
Empirical Volatility Dynamics — Research Dashboard
Main entry point for Streamlit application.

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Volatility Research Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Source+Serif+4:ital,wght@0,400;0,700;1,400&display=swap');
    
    .stApp {
        background-color: #0a0a0f;
        color: #e0e0e0;
    }
    
    h1, h2, h3 {
        font-family: 'Source Serif 4', Georgia, serif !important;
        color: #f0f0f0 !important;
    }
    
    .main-title {
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 2.8rem;
        font-weight: 700;
        color: #f0f0f0;
        margin-bottom: 0;
        letter-spacing: -0.02em;
    }
    
    .subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #7a8ba6;
        margin-top: 0.2rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    
    .math-box {
        background: linear-gradient(135deg, #12121a 0%, #1a1a2e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 8px;
        padding: 1.2rem;
        margin: 0.8rem 0;
        font-family: 'JetBrains Mono', monospace;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #12121a 0%, #1a1a2e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: #4fc3f7;
    }
    
    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #7a8ba6;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    
    .interpretation-box {
        background: #0d1117;
        border-left: 3px solid #4fc3f7;
        padding: 1rem 1.2rem;
        margin: 1rem 0;
        font-size: 0.9rem;
        line-height: 1.6;
        color: #b0bec5;
    }
    
    .stSidebar {
        background-color: #0d0d14;
    }
    
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #12121a 0%, #1a1a2e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 8px;
        padding: 0.8rem;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Configuration")
    
    asset = st.selectbox(
        "Asset",
        ["SPY", "AAPL", "JPM", "GLD", "BTC-USD", "ETH-USD"],
        index=0,
    )
    
    from datetime import date
    
    # Auto-adjust earliest possible date per asset
    ASSET_INCEPTION = {
        "SPY": date(2000, 1, 1),
        "AAPL": date(2000, 1, 1),
        "JPM": date(2000, 1, 1),
        "GLD": date(2004, 11, 18),
        "BTC-USD": date(2014, 9, 17),
        "ETH-USD": date(2017, 11, 9),
    }
    earliest = ASSET_INCEPTION.get(asset, date(2005, 1, 1))
    default_start = max(earliest, date(2005, 1, 1))

    start_date = st.date_input(
        "Start Date",
        value=default_start,
        min_value=earliest,
    )
    
    end_date = st.date_input(
        "End Date",
        value=date(2025, 1, 1),
    )
    
    st.markdown("---")
    st.markdown("### Model Settings")
    
    garch_dist = st.selectbox(
        "GARCH Innovation Distribution",
        ["t", "normal", "skewt"],
        index=0,
    )
    
    oos_fraction = st.slider(
        "Out-of-Sample Fraction",
        0.1, 0.5, 0.3, 0.05,
    )
    
    reestimate_freq = st.slider(
        "Re-estimation Frequency (days)",
        1, 22, 5,
    )
    
    st.markdown("---")
    st.markdown("### Strategy Settings")
    
    target_vol_pct = st.slider(
        "Target Annual Volatility (%)",
        5, 30, 15, 1,
    )
    target_vol = target_vol_pct / 100.0
    
    max_leverage = st.slider(
        "Maximum Leverage",
        1.0, 5.0, 2.0, 0.5,
    )

    st.markdown("---")
    st.markdown(
        '<p class="subtitle" style="font-size:0.7rem;">'
        'GARCH · EGARCH · GJR-GARCH · FIGARCH · HAR-RV<br>'
        'Heston · rBergomi</p>',
        unsafe_allow_html=True,
    )

import pandas as pd
import numpy as np

# ── Data Loading (cached) ─────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Fetching market data...")
def load_data(ticker, start, end):
    from data.loaders import DataLoader
    loader = DataLoader()
    df = loader.build_dataset(ticker, str(start), str(end))
    return df

# Load data
try:
    df = load_data(asset, start_date, end_date)
    data_loaded = True
except Exception as e:
    st.error(f"Failed to load data: {e}")
    data_loaded = False
    df = None

# ── Main Content ──────────────────────────────────────────────────────────
st.markdown('<p class="main-title">Empirical Volatility Dynamics</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">A Multi-Model Forecasting Framework with Economic Significance Analysis</p>',
    unsafe_allow_html=True,
)

if data_loaded and df is not None:
    # Quick stats bar
    col1, col2, col3, col4, col5 = st.columns(5)
    n_years = len(df) / 252
    with col1:
        st.metric("Asset", asset)
    with col2:
        st.metric("Observations", f"{len(df):,}")
    with col3:
        ann_vol = df["log_return"].std() * np.sqrt(252) * 100
        st.metric("Ann. Vol (daily σ × √252)", f"{ann_vol:.1f}%")
    with col4:
        # CAGR: (P_end / P_start)^(1/years) - 1
        total_return = df["price"].iloc[-1] / df["price"].iloc[0]
        cagr = (total_return ** (1 / n_years) - 1) * 100
        st.metric(f"CAGR ({n_years:.1f}yr)", f"{cagr:.1f}%")
    with col5:
        kurt = df["log_return"].kurtosis()
        st.metric("Excess Kurtosis", f"{kurt:.2f}")

    st.markdown("---")

    # ── TAB NAVIGATION ─────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Stylized Facts",
        "Model Zoo",
        "Stochastic Vol",
        "Forecast Arena",
        "Economic Value",
        "Appendix",
    ])

    # ═══════════════════════════════════════════════════════════════════
    # TAB 1: STYLIZED FACTS
    # ═══════════════════════════════════════════════════════════════════
    with tab1:
        from research.stylized_facts import StylizedFactsAnalyzer
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        analyzer = StylizedFactsAnalyzer(df)

        st.markdown("## Empirical Stylized Facts of Volatility")

        # ── 1. Volatility Clustering ──
        st.markdown("### 1. Volatility Clustering")

        clust = analyzer.volatility_clustering()

        col_a, col_b = st.columns(2)
        with col_a:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=df["log_return"].values[-1000:],
                mode="lines", name="Returns",
                line=dict(color="#4fc3f7", width=0.5),
            ))
            fig.update_layout(
                title="Return Series (Last 1000 Days)",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        with col_b:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=clust["lags"][1:51], y=clust["abs_return_acf"][1:51],
                name="|r_t| ACF", marker_color="#4fc3f7",
            ))
            fig.add_trace(go.Bar(
                x=clust["lags"][1:51], y=clust["return_acf"][1:51],
                name="r_t ACF", marker_color="#ff6b6b", opacity=0.6,
            ))
            conf = 1.96 / np.sqrt(len(df))
            fig.add_hline(y=conf, line_dash="dash", line_color="yellow", opacity=0.5)
            fig.add_hline(y=-conf, line_dash="dash", line_color="yellow", opacity=0.5)
            fig.update_layout(
                title="Autocorrelation: Returns vs |Returns|",
                template="plotly_dark", height=350, barmode="group",
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        st.markdown(f'<div class="interpretation-box">{clust["interpretation"]}</div>', unsafe_allow_html=True)

        # ── 2. Fat Tails ──
        st.markdown("### 2. Fat Tails (Leptokurtosis)")
        st.latex(r"\text{Excess Kurtosis} = E\left[\left(\frac{X-\mu}{\sigma}\right)^4\right] - 3")

        tails = analyzer.fat_tails_analysis()
        col_a, col_b = st.columns(2)

        with col_a:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=tails["hist_bins"], y=tails["hist_vals"],
                name="Empirical", marker_color="#4fc3f7", opacity=0.6,
            ))
            fig.add_trace(go.Scatter(
                x=tails["x_range"], y=tails["normal_pdf"],
                name="Normal", line=dict(color="#ff6b6b", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=tails["x_range"], y=tails["t_pdf"],
                name=f"Student-t (ν={tails['student_t_df']:.1f})",
                line=dict(color="#66bb6a", width=2),
            ))
            fig.update_layout(
                title="Return Distribution vs Fitted Densities",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        with col_b:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=tails["qq_normal"], y=tails["qq_empirical"],
                mode="markers", name="QQ Points",
                marker=dict(color="#4fc3f7", size=2),
            ))
            min_v = min(tails["qq_normal"].min(), tails["qq_empirical"].min())
            max_v = max(tails["qq_normal"].max(), tails["qq_empirical"].max())
            fig.add_trace(go.Scatter(
                x=[min_v, max_v], y=[min_v, max_v],
                mode="lines", name="45° line",
                line=dict(color="#ff6b6b", dash="dash"),
            ))
            fig.update_layout(
                title="QQ-Plot vs Normal Distribution",
                xaxis_title="Theoretical Quantiles",
                yaxis_title="Empirical Quantiles",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        st.markdown(f'<div class="interpretation-box">{tails["interpretation"]}</div>', unsafe_allow_html=True)

        # ── 3. Leverage Effect ──
        st.markdown("### 3. Leverage Effect (Asymmetry)")
        st.latex(r"\text{Corr}(r_t, \sigma^2_{t+k}) < 0 \quad \text{for } k > 0")

        lev = analyzer.leverage_effect()
        col_a, col_b = st.columns(2)

        with col_a:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=lev["lags"], y=lev["cross_correlation"],
                marker_color=np.where(lev["cross_correlation"] < 0, "#ff6b6b", "#4fc3f7"),
            ))
            fig.update_layout(
                title="Cross-Correlation: r_t vs σ²_{t+k}",
                xaxis_title="Lag k", yaxis_title="Correlation",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        with col_b:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=lev["news_impact_bins"], y=lev["news_impact_vol"],
                mode="markers+lines", marker=dict(color="#4fc3f7", size=4),
                line=dict(color="#4fc3f7", width=1),
            ))
            fig.add_vline(x=0, line_dash="dash", line_color="yellow", opacity=0.3)
            fig.update_layout(
                title="Empirical News Impact Curve",
                xaxis_title="Return ε_{t-1}", yaxis_title="E[σ²_t | ε_{t-1}]",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        st.markdown(f'<div class="interpretation-box">{lev["interpretation"]}</div>', unsafe_allow_html=True)

        # ── 4. Mean Reversion ──
        st.markdown("### 4. Volatility Mean Reversion")
        mr = analyzer.mean_reversion()

        fig = go.Figure()
        rv = mr["rv_series"]
        fig.add_trace(go.Scatter(
            x=rv.index, y=rv.values, mode="lines",
            name="22-day Realized Vol", line=dict(color="#4fc3f7", width=1),
        ))
        fig.add_hline(y=mr["unconditional_mean"], line_dash="dash",
                       line_color="#66bb6a", annotation_text=f"μ = {mr['unconditional_mean']:.4f}")
        fig.update_layout(
            title="Realized Volatility with Unconditional Mean",
            template="plotly_dark", height=350,
            paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig, width="stretch")
        st.markdown(f'<div class="interpretation-box">{mr["interpretation"]}</div>', unsafe_allow_html=True)

        # ── 5. Long Memory ──
        st.markdown("### 5. Long Memory")
        lm = analyzer.long_memory()

        col_a, col_b = st.columns(2)
        with col_a:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=lm["lags"][1:200], y=lm["acf_values"][1:200],
                mode="lines", line=dict(color="#4fc3f7", width=1),
            ))
            fig.update_layout(
                title="ACF of |r_t| — Hyperbolic Decay",
                xaxis_title="Lag", yaxis_title="Autocorrelation",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        with col_b:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=lm["log_lags"][:100], y=lm["log_acf"][:100],
                mode="markers", marker=dict(color="#4fc3f7", size=3),
            ))
            # Fit line
            if not np.isnan(lm["power_law_slope"]):
                x_fit = lm["log_lags"][:100]
                from scipy import stats as sp_stats
                sl, ic, _, _, _ = sp_stats.linregress(x_fit, lm["log_acf"][:100])
                fig.add_trace(go.Scatter(
                    x=x_fit, y=sl * x_fit + ic,
                    mode="lines", line=dict(color="#ff6b6b", dash="dash"),
                    name=f"Slope = {sl:.3f}",
                ))
            fig.update_layout(
                title="Log-Log ACF — Power Law Detection",
                xaxis_title="log(Lag)", yaxis_title="log(ACF)",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        st.markdown(f'<div class="interpretation-box">{lm["interpretation"]}</div>', unsafe_allow_html=True)

        # ── 6. Rough Path ──
        st.markdown("### 6. Rough Volatility Signature")
        st.latex(r"E\left[|\log RV_{t+\Delta} - \log RV_t|^q\right] \sim \Delta^{qH}, \quad H \approx 0.1")

        rp = analyzer.rough_path_analysis()

        fig = go.Figure()
        for q_key, color in [("q1", "#4fc3f7"), ("q2", "#66bb6a")]:
            data = rp[q_key]
            fig.add_trace(go.Scatter(
                x=data["log_deltas"], y=data["log_moments"],
                mode="markers", marker=dict(color=color, size=4),
                name=f"q={q_key[-1]} (H={data['H_estimate']:.3f})",
            ))
            # Fit line
            sl = data["slope"]
            ic = data["log_moments"][0] - sl * data["log_deltas"][0]
            fig.add_trace(go.Scatter(
                x=data["log_deltas"], y=sl * data["log_deltas"] + ic,
                mode="lines", line=dict(color=color, dash="dash"),
                showlegend=False,
            ))
        fig.update_layout(
            title="Variogram: Roughness of Log Realized Volatility",
            xaxis_title="log(Δ)", yaxis_title="log(m_q(Δ))",
            template="plotly_dark", height=400,
            paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig, width="stretch")
        st.markdown(f'<div class="interpretation-box">{rp["interpretation"]}</div>', unsafe_allow_html=True)

        # ── 7. Variance Risk Premium ──
        st.markdown("### 7. Variance Risk Premium")
        st.latex(r"VRP_t = IV_t^2 - RV_t^2 > 0 \quad \text{(options are systematically expensive)}")

        vrp_data = analyzer.variance_risk_premium()

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4])
        fig.add_trace(go.Scatter(
            x=vrp_data["dates"], y=np.sqrt(vrp_data["implied_var"]) * 100,
            name="Implied Vol (VIX)", line=dict(color="#ff6b6b", width=1),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=vrp_data["dates"], y=np.sqrt(vrp_data["realized_var"]) * 100,
            name="Realized Vol", line=dict(color="#4fc3f7", width=1),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=vrp_data["dates"], y=vrp_data["vrp"] * 100,
            name="VRP", fill="tozeroy",
            fillcolor="rgba(79,195,247,0.1)",
            line=dict(color="#66bb6a", width=1),
        ), row=2, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="yellow", opacity=0.3, row=2, col=1)
        fig.update_layout(
            title="Implied vs Realized Volatility & Variance Risk Premium",
            template="plotly_dark", height=500,
            paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig, width="stretch")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean VRP", f"{vrp_data['mean_vrp']*100:.4f}%")
        with col2:
            st.metric("% Time Positive", f"{vrp_data['pct_positive']:.1f}%")
        with col3:
            st.metric("t-statistic", f"{vrp_data['t_statistic']:.2f}")
        st.markdown(f'<div class="interpretation-box">{vrp_data["interpretation"]}</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════
    # TAB 2: MODEL ZOO
    # ═══════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("## Model Zoo — Estimation and Diagnostics")

        from research.models.garch_family import fit_all_garch, garch_comparison_table, GARCHFamily
        from research.models.har_rv import HARRV

        returns = df["log_return"].values

        # ── Fit all GARCH models ──
        with st.spinner("Estimating GARCH family models..."):
            garch_models = fit_all_garch(returns, dist=garch_dist)

        if garch_models:
            st.markdown("### GARCH Family Comparison")

            # Comparison table
            comp_table = garch_comparison_table(garch_models)
            st.dataframe(
                comp_table.style.format({
                    "Log-Likelihood": "{:.2f}",
                    "AIC": "{:.2f}",
                    "BIC": "{:.2f}",
                    "Persistence": "{:.4f}",
                    "Half-Life (days)": "{:.1f}",
                }).background_gradient(subset=["AIC"], cmap="RdYlGn_r"),
                width="stretch",
            )

            # ── Conditional Volatility Plot ──
            st.markdown("### Conditional Volatility Estimates")
            fig = go.Figure()
            colors = {"GARCH": "#4fc3f7", "EGARCH": "#ff6b6b", "GJR-GARCH": "#66bb6a", "FIGARCH": "#ffa726"}
            for name, model in garch_models.items():
                vol = model.get_conditional_volatility() * np.sqrt(252) * 100
                fig.add_trace(go.Scatter(
                    x=df.index[-len(vol):], y=vol,
                    name=name, line=dict(color=colors.get(name, "#ffffff"), width=1),
                ))
            fig.update_layout(
                title="Annualized Conditional Volatility (σ_t × √252)",
                yaxis_title="Volatility (%)",
                template="plotly_dark", height=400,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

            # ── News Impact Curves ──
            st.markdown("### News Impact Curves")
            st.latex(r"\sigma^2_t = f(\varepsilon_{t-1}) \quad \text{— How past shocks affect current volatility}")

            fig = go.Figure()
            for name, model in garch_models.items():
                try:
                    nic = model.news_impact_curve()
                    fig.add_trace(go.Scatter(
                        x=nic["shocks"] * 100, y=nic["conditional_variance"] * 10000,
                        name=name, line=dict(color=colors.get(name, "#ffffff"), width=2),
                    ))
                except:
                    pass
            fig.add_vline(x=0, line_dash="dash", line_color="yellow", opacity=0.3)
            fig.update_layout(
                title="News Impact Curves — Asymmetric Response to Shocks",
                xaxis_title="Shock ε_{t-1} (% return)",
                yaxis_title="Conditional Variance (bp²)",
                template="plotly_dark", height=400,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

            # ── Model Diagnostics ──
            st.markdown("### Residual Diagnostics")
            selected_model = st.selectbox("Select model for diagnostics:", list(garch_models.keys()))
            
            if selected_model in garch_models:
                diag = garch_models[selected_model].get_diagnostics()
                
                col_a, col_b = st.columns(2)
                with col_a:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=diag["qq_theoretical"], y=diag["qq_empirical"],
                        mode="markers", marker=dict(color="#4fc3f7", size=2),
                    ))
                    rng = [diag["qq_theoretical"].min(), diag["qq_theoretical"].max()]
                    fig.add_trace(go.Scatter(x=rng, y=rng, mode="lines",
                                              line=dict(color="#ff6b6b", dash="dash")))
                    fig.update_layout(
                        title=f"{selected_model} — QQ Plot of Standardized Residuals",
                        template="plotly_dark", height=350,
                        paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                    )
                    st.plotly_chart(fig, width="stretch")

                with col_b:
                    st.markdown("**Ljung-Box Tests (Standardized Residuals)**")
                    st.dataframe(diag["ljung_box_z"])
                    st.markdown("**Ljung-Box Tests (Squared Std. Residuals)**")
                    st.dataframe(diag["ljung_box_z2"])
                    st.metric("Residual Kurtosis", f"{diag['resid_kurtosis']:.3f}")

        # ── HAR-RV ──
        st.markdown("---")
        st.markdown("### HAR-RV Model")
        st.latex(r"RV_t = \beta_0 + \beta_D \cdot RV_{t-1} + \beta_W \cdot \overline{RV}_{t-5:t-1} + \beta_M \cdot \overline{RV}_{t-22:t-1} + \varepsilon_t")

        with st.spinner("Estimating HAR-RV..."):
            har = HARRV(include_jumps=False)
            har.fit(returns)
            har_j = HARRV(include_jumps=True)
            har_j.fit(returns)

        st.markdown("**HAR-RV Regression Coefficients (HAC Standard Errors)**")
        st.dataframe(har.get_regression_summary().style.format({
            "Estimate": "{:.6f}", "HAC Std Error": "{:.6f}",
            "t-stat": "{:.3f}", "p-value": "{:.4f}",
        }))

        har_diag = har.get_diagnostics()
        st.metric("R²", f"{har_diag['r_squared']:.4f}")
        st.metric("Adjusted R²", f"{har_diag['adj_r_squared']:.4f}")

        # ── Heston Stochastic Volatility ──
        st.markdown("---")
        st.markdown("### Heston Stochastic Volatility — Heston (1993)")
        st.latex(r"dV_t = \kappa(\theta - V_t)\,dt + \xi\sqrt{V_t}\,dW^V_t, \quad \mathrm{Corr}(dW^S, dW^V) = \rho")

        from research.models.heston import HestonModel

        with st.spinner("Estimating Heston model..."):
            heston_model = HestonModel()
            heston_model.fit(returns)

        h_params = heston_model.get_params()
        col_h1, col_h2, col_h3, col_h4, col_h5 = st.columns(5)
        col_h1.metric("κ (mean rev.)", f"{h_params['kappa']:.2f}")
        col_h2.metric("θ (long-run var)", f"{h_params['theta']:.4f}")
        col_h3.metric("ξ (vol-of-vol)", f"{h_params['xi']:.3f}")
        col_h4.metric("ρ (leverage)", f"{h_params['rho']:.3f}")
        col_h5.metric("Feller ratio", f"{h_params['feller_ratio']:.2f}")

        feller_ok = h_params['feller_ratio'] >= 1.0
        if feller_ok:
            st.markdown('<div class="interpretation-box">✅ <b>Feller condition satisfied</b> (2κθ ≥ ξ²): variance process stays strictly positive.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="interpretation-box">⚠️ <b>Feller condition violated</b> (2κθ < ξ²): variance can reach zero, requiring boundary treatment.</div>', unsafe_allow_html=True)

        col_hd1, col_hd2 = st.columns(2)
        with col_hd1:
            st.metric("AIC", f"{heston_model.aic():.1f}")
        with col_hd2:
            st.metric("Half-life (days)", f"{heston_model.half_life():.1f}")

        # ── Rough Volatility (rBergomi) ──
        st.markdown("---")
        st.markdown("### Rough Volatility (rBergomi) — Gatheral, Jaisson, Rosenbaum (2018)")
        st.latex(r"V_t = \xi_0 \cdot \exp\!\left\{\eta\,\hat{W}^H_t - \tfrac{1}{2}\eta^2 t^{2H}\right\}, \quad H \approx 0.1")

        from research.models.rough_vol import RoughVolModel

        with st.spinner("Estimating rough volatility model..."):
            rv_model = RoughVolModel()
            rv_model.fit(returns)

        r_params = rv_model.get_params()
        col_r1, col_r2, col_r3, col_r4 = st.columns(4)
        col_r1.metric("H (Hurst)", f"{r_params['H']:.3f}")
        col_r2.metric("η (vol-of-vol)", f"{r_params['eta']:.3f}")
        col_r3.metric("ρ (leverage)", f"{r_params['rho']:.3f}")
        col_r4.metric("ξ₀ (fwd var)", f"{r_params['xi0']:.4f}")

        is_rough = r_params['H'] < 0.5
        if is_rough:
            st.markdown(f'<div class="interpretation-box">✅ <b>Rough volatility confirmed</b>: H = {r_params["H"]:.3f} < 0.5. '
                        f'Volatility paths are rougher than standard Brownian motion, consistent with empirical findings.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="interpretation-box">ℹ️ H = {r_params["H"]:.3f} ≥ 0.5. Volatility is not "rough" for this asset/period.</div>',
                        unsafe_allow_html=True)

        # ── Cross-Model Conditional Volatility ──
        st.markdown("---")
        st.markdown("### All Models — Conditional Volatility Comparison")

        fig = go.Figure()
        all_models = {}
        if garch_models:
            all_models.update(garch_models)
        all_models["Heston"] = heston_model
        all_models["rBergomi"] = rv_model

        extended_colors = {
            "GARCH": "#4fc3f7", "EGARCH": "#ff6b6b", "GJR-GARCH": "#66bb6a",
            "FIGARCH": "#ffa726", "Heston": "#e040fb", "rBergomi": "#00e5ff",
        }
        for name, model in all_models.items():
            try:
                vol = model.get_conditional_volatility() * np.sqrt(252) * 100
                fig.add_trace(go.Scatter(
                    x=df.index[-len(vol):], y=vol,
                    name=name, line=dict(color=extended_colors.get(name, "#ffffff"), width=1),
                ))
            except Exception:
                pass
        fig.update_layout(
            title="All Models — Annualized Conditional Volatility (σ_t × √252)",
            yaxis_title="Volatility (%)",
            template="plotly_dark", height=450,
            paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig, width="stretch")

    # ═══════════════════════════════════════════════════════════════════
    # TAB 3: STOCHASTIC VOLATILITY — IV SMILES & SIMULATION
    # ═══════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("## Stochastic Volatility — Smiles & Simulation")

        from research.models.heston import (
            HestonModel, heston_call_price_fft, implied_vol_from_price,
            simulate_heston_paths, calibrate_heston,
        )
        from research.models.rough_vol import (
            RoughVolModel, rbergomi_iv_smile, simulate_rbergomi,
            estimate_hurst_variogram,
        )

        returns = df["log_return"].values

        # ── Fit both models ──
        with st.spinner("Estimating Heston and rBergomi models..."):
            heston_m = HestonModel()
            heston_m.fit(returns)
            rv_m = RoughVolModel()
            rv_m.fit(returns)

        # ── IV Smile Comparison ──
        st.markdown("### Implied Volatility Smile Comparison")
        st.markdown("*Model-implied IV surfaces reveal how each model captures skew and curvature.*")

        col_s1, col_s2, col_s3 = st.columns(3)
        tau_days = col_s1.selectbox("Maturity (days)", [7, 14, 30, 60, 90, 180], index=2)
        tau = tau_days / 365
        n_mc_paths = col_s2.selectbox("MC paths (rBergomi)", [10000, 25000, 50000], index=1)
        moneyness_width = col_s3.selectbox("Moneyness range", ["0.85–1.15", "0.80–1.20", "0.90–1.10"], index=0)

        mn_map = {"0.85–1.15": (0.85, 1.15), "0.80–1.20": (0.80, 1.20), "0.90–1.10": (0.90, 1.10)}
        mn_range = mn_map[moneyness_width]

        if st.button("Generate IV Smiles", type="primary"):
            with st.spinner("Computing smiles (Heston FFT + rBergomi MC)..."):
                smile_heston = heston_m.generate_iv_smile(
                    S0=100, tau=tau, moneyness_range=mn_range, n_strikes=31,
                )
                smile_rberg = rv_m.generate_iv_smile(
                    S0=100, tau=tau, moneyness_range=mn_range, n_strikes=31,
                    n_paths=n_mc_paths, n_steps=max(50, tau_days * 2),
                )

            fig = go.Figure()
            # Heston smile
            valid_h = np.isfinite(smile_heston['implied_vols'])
            fig.add_trace(go.Scatter(
                x=smile_heston['moneyness'][valid_h],
                y=smile_heston['implied_vols'][valid_h] * 100,
                name="Heston", mode="lines+markers",
                line=dict(color="#e040fb", width=2),
                marker=dict(size=4),
            ))
            # rBergomi smile
            valid_r = np.isfinite(smile_rberg['implied_vols'])
            fig.add_trace(go.Scatter(
                x=smile_rberg['moneyness'][valid_r],
                y=smile_rberg['implied_vols'][valid_r] * 100,
                name="rBergomi", mode="lines+markers",
                line=dict(color="#00e5ff", width=2),
                marker=dict(size=4),
            ))
            fig.add_vline(x=1.0, line_dash="dash", line_color="yellow", opacity=0.3,
                          annotation_text="ATM", annotation_position="top")
            fig.update_layout(
                title=f"Model-Implied Volatility Smile — τ = {tau_days} days",
                xaxis_title="Moneyness (K/S)",
                yaxis_title="Implied Volatility (%)",
                template="plotly_dark", height=450,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

            st.markdown('<div class="interpretation-box">'
                        '<b>Heston</b> generates skew through stochastic variance + leverage (ρ < 0). '
                        '<b>rBergomi</b> generates steeper short-maturity skew through rough paths (H ≈ 0.1), '
                        'better matching the empirical term structure of the smile.</div>',
                        unsafe_allow_html=True)

            # ── Call Price Comparison ──
            st.markdown("### Call Prices by Strike")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=smile_heston['moneyness'], y=smile_heston['call_prices'],
                name="Heston (FFT)", line=dict(color="#e040fb", width=2),
            ))
            fig2.add_trace(go.Scatter(
                x=smile_rberg['moneyness'], y=smile_rberg['call_prices'],
                name="rBergomi (MC)", line=dict(color="#00e5ff", width=2),
            ))
            fig2.update_layout(
                title="European Call Prices by Moneyness",
                xaxis_title="Moneyness (K/S)", yaxis_title="Call Price",
                template="plotly_dark", height=350,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig2, width="stretch")

        # ── Monte Carlo Paths ──
        st.markdown("---")
        st.markdown("### Monte Carlo Path Simulation")
        st.markdown("*Visualize sample paths from each model to see qualitative differences.*")

        if st.button("Simulate Paths"):
            h_params = heston_m.get_params()
            r_params = rv_m.get_params()

            with st.spinner("Running Monte Carlo..."):
                sim_h = simulate_heston_paths(
                    S0=100, v0=h_params['v0'], kappa=h_params['kappa'],
                    theta=h_params['theta'], xi=h_params['xi'], rho=h_params['rho'],
                    r=0.0, T=1.0, n_steps=252, n_paths=500, seed=42,
                )
                sim_r = simulate_rbergomi(
                    S0=100, xi0=r_params['xi0'], eta=r_params['eta'],
                    H=r_params['H'], rho=r_params['rho'],
                    T=1.0, n_steps=252, n_paths=500, seed=42,
                )

            col_mc1, col_mc2 = st.columns(2)

            with col_mc1:
                fig = go.Figure()
                for i in range(min(20, sim_h['S'].shape[0])):
                    fig.add_trace(go.Scatter(
                        y=sim_h['S'][i], mode='lines', showlegend=False,
                        line=dict(color="#e040fb", width=0.5), opacity=0.4,
                    ))
                fig.add_trace(go.Scatter(
                    y=np.mean(sim_h['S'], axis=0), mode='lines',
                    name="Mean", line=dict(color="#ffffff", width=2),
                ))
                fig.update_layout(
                    title="Heston — Price Paths", yaxis_title="Price",
                    xaxis_title="Days", template="plotly_dark", height=350,
                    paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                    margin=dict(l=40, r=20, t=40, b=30),
                )
                st.plotly_chart(fig, width="stretch")

            with col_mc2:
                fig = go.Figure()
                for i in range(min(20, sim_r['S'].shape[0])):
                    fig.add_trace(go.Scatter(
                        y=sim_r['S'][i], mode='lines', showlegend=False,
                        line=dict(color="#00e5ff", width=0.5), opacity=0.4,
                    ))
                fig.add_trace(go.Scatter(
                    y=np.mean(sim_r['S'], axis=0), mode='lines',
                    name="Mean", line=dict(color="#ffffff", width=2),
                ))
                fig.update_layout(
                    title="rBergomi — Price Paths", yaxis_title="Price",
                    xaxis_title="Days", template="plotly_dark", height=350,
                    paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                    margin=dict(l=40, r=20, t=40, b=30),
                )
                st.plotly_chart(fig, width="stretch")

            # Variance paths
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                fig = go.Figure()
                for i in range(min(20, sim_h['V'].shape[0])):
                    fig.add_trace(go.Scatter(
                        y=sim_h['V'][i] * 100, mode='lines', showlegend=False,
                        line=dict(color="#e040fb", width=0.5), opacity=0.4,
                    ))
                fig.add_trace(go.Scatter(
                    y=np.mean(sim_h['V'], axis=0) * 100, mode='lines',
                    name="Mean", line=dict(color="#ffffff", width=2),
                ))
                fig.update_layout(
                    title="Heston — Variance Paths", yaxis_title="Variance (%²)",
                    xaxis_title="Days", template="plotly_dark", height=350,
                    paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                    margin=dict(l=40, r=20, t=40, b=30),
                )
                st.plotly_chart(fig, width="stretch")

            with col_v2:
                fig = go.Figure()
                for i in range(min(20, sim_r['V'].shape[0])):
                    fig.add_trace(go.Scatter(
                        y=sim_r['V'][i] * 100, mode='lines', showlegend=False,
                        line=dict(color="#00e5ff", width=0.5), opacity=0.4,
                    ))
                fig.add_trace(go.Scatter(
                    y=np.mean(sim_r['V'], axis=0) * 100, mode='lines',
                    name="Mean", line=dict(color="#ffffff", width=2),
                ))
                fig.update_layout(
                    title="rBergomi — Variance Paths", yaxis_title="Variance (%²)",
                    xaxis_title="Days", template="plotly_dark", height=350,
                    paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                    margin=dict(l=40, r=20, t=40, b=30),
                )
                st.plotly_chart(fig, width="stretch")

            st.markdown('<div class="interpretation-box">'
                        '<b>Key difference:</b> Heston variance follows a smooth diffusion (Markovian, exponential mean reversion). '
                        'rBergomi variance is much more irregular (rough paths, power-law memory). '
                        'The roughness generates realistic short-term clustering and steep short-maturity skew.</div>',
                        unsafe_allow_html=True)

        # ── Hurst Exponent Analysis ──
        st.markdown("---")
        st.markdown("### Hurst Exponent — Is Volatility Rough?")
        st.latex(r"E\!\left[\left|\log RV_{t+\Delta} - \log RV_t\right|^q\right] \sim \Delta^{qH} \implies H \approx 0.1 \text{ (rough)}")

        sq_ret = returns ** 2
        rv_5d = np.array([
            np.mean(sq_ret[max(0, i-5):i]) if i >= 5 else np.mean(sq_ret[:max(i,1)])
            for i in range(1, len(returns) + 1)
        ])
        log_rv = np.log(np.maximum(rv_5d, 1e-10))
        hurst_res = estimate_hurst_variogram(log_rv, max_lag=min(60, len(returns) // 5))

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            fig = go.Figure()
            for q in [1, 2]:
                key = f"q{q}"
                if key in hurst_res:
                    r = hurst_res[key]
                    fig.add_trace(go.Scatter(
                        x=r['log_deltas'], y=r['log_moments'],
                        name=f"q={q} (H={r['H_estimate']:.3f})",
                        mode="markers+lines",
                        line=dict(width=2),
                    ))
                    # Regression line
                    x_fit = r['log_deltas']
                    y_fit = r['slope'] * x_fit + (r['log_moments'][0] - r['slope'] * x_fit[0])
                    fig.add_trace(go.Scatter(
                        x=x_fit, y=y_fit, mode="lines",
                        line=dict(dash="dash", width=1), showlegend=False,
                    ))
            fig.update_layout(
                title="Variogram: log m_q(Δ) vs log Δ",
                xaxis_title="log(Δ)", yaxis_title="log(m_q)",
                template="plotly_dark", height=400,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

        with col_h2:
            st.markdown("**Hurst Exponent Estimates**")
            for q in [1, 2]:
                key = f"q{q}"
                if key in hurst_res:
                    r = hurst_res[key]
                    st.metric(f"H (q={q})", f"{r['H_estimate']:.4f} ± {r['std_err']:.4f}")
                    st.caption(f"R² of fit: {r['r_squared']:.4f}")

            st.metric("Average H", f"{hurst_res['average_H']:.4f}")

            if hurst_res['is_rough']:
                st.success(f"H = {hurst_res['average_H']:.3f} < 0.5 → **Volatility is rough**")
            else:
                st.info(f"H = {hurst_res['average_H']:.3f} ≥ 0.5 → Standard (non-rough)")

    # ═══════════════════════════════════════════════════════════════════
    # TAB 4: FORECAST ARENA
    # ═══════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("## Forecast Arena — Rigorous Model Comparison")

        from research.forecasting.forecast_engine import ForecastEngine

        # Model specifications
        model_specs = {
            "GARCH": {"type": "GARCH", "dist": garch_dist},
            "EGARCH": {"type": "EGARCH", "dist": garch_dist},
            "GJR-GARCH": {"type": "GJR-GARCH", "dist": garch_dist},
            "HAR-RV": {"type": "HAR-RV"},
        }

        # Add FIGARCH if checkbox
        include_figarch = st.checkbox("Include FIGARCH (slower)", value=False)
        if include_figarch:
            model_specs["FIGARCH"] = {"type": "FIGARCH", "dist": garch_dist}

        include_heston = st.checkbox("Include Heston stochastic vol", value=False)
        if include_heston:
            model_specs["Heston"] = {"type": "Heston"}

        include_rbergomi = st.checkbox("Include rBergomi rough vol", value=False)
        if include_rbergomi:
            model_specs["rBergomi"] = {"type": "rBergomi"}

        if st.button("Run Forecast Competition", type="primary"):
            engine = ForecastEngine(
                returns=returns,
                dates=df.index,
                oos_fraction=oos_fraction,
                reestimate_every=reestimate_freq,
            )

            with st.spinner("Running out-of-sample forecasting (this may take a few minutes)..."):
                results = engine.run(model_specs, horizon=1, show_progress=False)

            st.success(f"Forecasting complete! {results['n_oos']} out-of-sample observations.")

            # ── Loss Function Table ──
            st.markdown("### Loss Function Comparison")
            st.markdown("*Lower is better. QLIKE is the preferred metric (Patton, 2011).*")
            loss_df = results["comparison"]["losses"]
            st.dataframe(
                loss_df.style.format("{:.8f}").highlight_min(axis=0, color="#1a472a"),
                width="stretch",
            )

            # ── Mincer-Zarnowitz ──
            st.markdown("### Mincer-Zarnowitz Regressions")
            st.latex(r"\sigma^2_t = a + b \cdot \hat{h}_t + \varepsilon_t \quad \text{Test } H_0: a=0, b=1")

            mz_data = results["comparison"]["mincer_zarnowitz"]
            mz_rows = []
            for name, mz in mz_data.items():
                mz_rows.append({
                    "Model": name,
                    "Intercept (a)": mz["intercept"],
                    "Slope (b)": mz["slope"],
                    "R²": mz["r_squared"],
                    "F-test p-value": mz["f_pvalue"],
                })
            st.dataframe(pd.DataFrame(mz_rows).set_index("Model").style.format({
                "Intercept (a)": "{:.6f}", "Slope (b)": "{:.4f}",
                "R²": "{:.4f}", "F-test p-value": "{:.4f}",
            }))

            # ── Diebold-Mariano Tests ──
            st.markdown("### Diebold-Mariano Pairwise Tests")
            st.markdown("*Negative DM stat = Model A is better. p < 0.05 = significant difference.*")

            dm_data = results["comparison"]["diebold_mariano"]
            dm_rows = []
            for (m_a, m_b), dm in dm_data.items():
                dm_rows.append({
                    "Model A": m_a,
                    "Model B": m_b,
                    "DM Statistic": dm["dm_statistic"],
                    "p-value": dm["p_value"],
                    "Better Model": m_a if dm["model_a_better"] else m_b,
                    "Significant": "Yes" if dm["significant"] else "No",
                })
            st.dataframe(pd.DataFrame(dm_rows).style.format({
                "DM Statistic": "{:.3f}", "p-value": "{:.4f}",
            }))

            # ── Model Confidence Set ──
            st.markdown("### Model Confidence Set (MCS)")
            mcs = results["comparison"]["model_confidence_set"]
            st.markdown(f"**MCS at α = {mcs['alpha']}:** The following models are statistically "
                        f"indistinguishable from the best:")
            for m in mcs["included"]:
                st.markdown(f"- INCLUDED: **{m}**")
            if mcs["eliminated"]:
                st.markdown("**Eliminated:**")
                for m, p in mcs["eliminated"]:
                    st.markdown(f"- ELIMINATED: {m} (p = {p:.4f})")

            # ── Cumulative Loss Plot ──
            st.markdown("### Cumulative Loss Differentials")
            cum_loss = engine.cumulative_loss_plot_data(loss_fn="QLIKE")
            fig = go.Figure()
            for col in cum_loss.columns:
                fig.add_trace(go.Scatter(
                    y=cum_loss[col].values, name=col,
                    line=dict(width=2),
                ))
            fig.add_hline(y=0, line_dash="dash", line_color="yellow", opacity=0.3)
            fig.update_layout(
                title="Cumulative QLIKE Loss Differential (relative to first model)",
                yaxis_title="Cumulative Loss Differential",
                template="plotly_dark", height=400,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

            # Store results in session state for Economic Value tab
            st.session_state["forecast_results"] = results
            st.session_state["forecast_returns"] = returns
            st.session_state["forecast_df"] = df

    # ═══════════════════════════════════════════════════════════════════
    # TAB 5: ECONOMIC VALUE
    # ═══════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown("## Economic Significance")

        if "forecast_results" not in st.session_state:
            st.warning("Run the Forecast Arena first to generate forecasts for economic analysis.")
        else:
            results = st.session_state["forecast_results"]
            from research.economics.vol_targeting import VolTargetingStrategy
            from research.economics.vrp_strategy import VRPStrategy

            forecasts = results["forecasts"]
            realized = results["realized"]
            oos_returns = returns[len(returns) - len(realized):]
            oos_dates = results["dates"]

            # ── Volatility Targeting ──
            st.markdown("### Strategy 1: Volatility Targeting")
            st.latex(r"w_t = \frac{\sigma_{\text{target}}}{\hat{\sigma}_t}")

            vt = VolTargetingStrategy(target_vol=target_vol, max_leverage=max_leverage)
            vt_results = vt.compare_models(oos_returns, forecasts, oos_dates)

            st.markdown("**Performance Comparison**")
            st.dataframe(
                vt_results["comparison_table"].style.format({
                    "annualized_return": "{:.2%}",
                    "annualized_vol": "{:.2%}",
                    "sharpe_ratio": "{:.3f}",
                    "sortino_ratio": "{:.3f}",
                    "max_drawdown": "{:.2%}",
                    "calmar_ratio": "{:.3f}",
                }),
                width="stretch",
            )

            # Equity curves
            fig = go.Figure()
            first_model = list(vt_results["model_results"].keys())[0]
            bh_eq = vt_results["model_results"][first_model]["equity_benchmark"]
            eq_dates = vt_results["model_results"][first_model].get("dates")
            fig.add_trace(go.Scatter(
                x=eq_dates, y=bh_eq, name="Buy-and-Hold",
                line=dict(color="#ffffff", width=1, dash="dot"),
            ))
            model_colors = ["#4fc3f7", "#ff6b6b", "#66bb6a", "#ffa726", "#ab47bc"]
            for i, (name, res) in enumerate(vt_results["model_results"].items()):
                fig.add_trace(go.Scatter(
                    x=eq_dates, y=res["equity_managed"],
                    name=f"VolTarget ({name})",
                    line=dict(color=model_colors[i % len(model_colors)], width=2),
                ))
            fig.update_layout(
                title="Equity Curves: Volatility Targeting vs Buy-and-Hold",
                yaxis_title="Growth of $1",
                template="plotly_dark", height=450,
                paper_bgcolor="#0a0a0f", plot_bgcolor="#0a0a0f",
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig, width="stretch")

            # ── VRP Strategy ──
            st.markdown("### Strategy 2: Variance Risk Premium Harvesting")
            st.latex(r"VRP_t = IV_t^2 - \hat{E}_t[RV_{t+1}^2] \quad \Rightarrow \quad \text{Sell vol when VRP is high}")

            # Need implied var for OOS period
            orig_df = st.session_state["forecast_df"]
            oos_iv = orig_df["implied_var"].values[-len(realized):]

            vrp_strat = VRPStrategy()
            vrp_results = vrp_strat.compare_models(oos_returns, oos_iv, forecasts, oos_dates)

            st.markdown("**VRP Strategy Performance**")
            st.dataframe(
                vrp_results["comparison_table"].style.format({
                    "annualized_return": "{:.2%}",
                    "annualized_vol": "{:.2%}",
                    "sharpe_ratio": "{:.3f}",
                    "max_drawdown": "{:.2%}",
                }),
                width="stretch",
            )

    # ═══════════════════════════════════════════════════════════════════
    # TAB 6: APPENDIX
    # ═══════════════════════════════════════════════════════════════════
    with tab6:
        st.markdown("## Technical Appendix")

        st.markdown("### Mathematical Specifications")

        with st.expander("GARCH(1,1) — Bollerslev (1986)", expanded=True):
            st.latex(r"\sigma^2_t = \omega + \alpha \varepsilon^2_{t-1} + \beta \sigma^2_{t-1}")
            st.markdown("""
            **Constraints:** ω > 0, α ≥ 0, β ≥ 0, α + β < 1 (covariance stationarity)
            
            **Unconditional variance:** σ² = ω / (1 − α − β)
            
            **Half-life of volatility shock:** h = ln(2) / (−ln(α + β))
            
            **Estimation:** Maximum Likelihood with Student-t innovations:
            """)
            st.latex(r"f(z_t; \nu) = \frac{\Gamma((\nu+1)/2)}{\sqrt{(\nu-2)\pi}\,\Gamma(\nu/2)} \left(1 + \frac{z_t^2}{\nu-2}\right)^{-(\nu+1)/2}")

        with st.expander("EGARCH(1,1) — Nelson (1991)", expanded=False):
            st.latex(r"\ln(\sigma^2_t) = \omega + \beta \ln(\sigma^2_{t-1}) + \alpha\left[|z_{t-1}| - E|z_{t-1}|\right] + \gamma z_{t-1}")
            st.markdown("""
            **Key advantage:** Models log-variance, so no positivity constraints needed.
            
            **Leverage effect:** γ < 0 means negative shocks increase volatility more.
            
            **News Impact Curve** is exponential and asymmetric.
            """)

        with st.expander("GJR-GARCH(1,1) — Glosten, Jagannathan, Runkle (1993)", expanded=False):
            st.latex(r"\sigma^2_t = \omega + (\alpha + \gamma \cdot \mathbb{1}_{\{\varepsilon_{t-1}<0\}}) \varepsilon^2_{t-1} + \beta \sigma^2_{t-1}")
            st.markdown("""
            **Indicator function:** I_{t-1} = 1 if ε_{t-1} < 0, capturing the leverage effect.
            
            **Persistence:** α + β + γ/2 < 1 for stationarity.
            
            **News Impact Curve** is piecewise linear (kinked at ε = 0).
            """)

        with st.expander("HAR-RV — Corsi (2009)", expanded=False):
            st.latex(r"RV_t = \beta_0 + \beta_D RV_{t-1} + \beta_W \overline{RV}_{t-5:t-1} + \beta_M \overline{RV}_{t-22:t-1} + \varepsilon_t")
            st.markdown("""
            **Heterogeneous Market Hypothesis:** Different trader types (daily, weekly, 
            monthly horizon) create multi-frequency volatility patterns.
            
            **Estimation:** Simple OLS with HAC (Newey-West) standard errors.
            
            **R/S component averages:** RV_{t-h:t-1} = (1/h) Σ RV_{t-i} for i=1..h
            """)

        with st.expander("Heston Stochastic Volatility — Heston (1993)", expanded=False):
            st.latex(r"""
            \begin{aligned}
            dS_t &= \mu S_t\,dt + \sqrt{V_t}\, S_t\, dW^S_t \\
            dV_t &= \kappa(\theta - V_t)\,dt + \xi\sqrt{V_t}\, dW^V_t \\
            \mathrm{Corr}(dW^S, dW^V) &= \rho
            \end{aligned}
            """)
            st.markdown("""
            **Parameters:** κ (mean reversion speed), θ (long-run variance), 
            ξ (vol-of-vol), ρ (leverage correlation), V₀ (initial variance).
            
            **Feller condition:** 2κθ ≥ ξ² ensures variance stays strictly positive.
            
            **Characteristic function:** Closed-form via Riccati ODEs. Uses the 
            numerically stable "good" formulation of Albrecher et al. (2007).
            
            **Option pricing:** Carr-Madan FFT (1999) with Simpson's rule integration.
            
            **Calibration:** Differential evolution + L-BFGS-B polish, minimizing 
            vega-weighted IV RMSE.
            
            **Variance forecast:** E[V_{t+h}] = θ + (V_t − θ)·exp(−κh)
            """)

        with st.expander("Rough Volatility (rBergomi) — Bayer, Friz, Gatheral (2016)", expanded=False):
            st.latex(r"""
            \begin{aligned}
            V_t &= \xi_0 \cdot \exp\!\left\{\eta\,\hat{W}^H_t - \tfrac{1}{2}\eta^2 t^{2H}\right\} \\
            \hat{W}^H_t &= \sqrt{2H} \int_0^t (t-s)^{H-1/2}\, dW_s
            \end{aligned}
            """)
            st.markdown("""
            **Key insight** (Gatheral, Jaisson, Rosenbaum 2018): Log realized volatility 
            behaves like fractional Brownian motion with H ≈ 0.1, much rougher than 
            standard BM (H = 0.5).
            
            **Parameters:** H (Hurst exponent, ≈0.1), η (vol-of-vol), ρ (correlation), 
            ξ₀ (forward variance curve).
            
            **Hurst estimation:** Variogram method on log(RV):
            E[|log RV_{t+Δ} − log RV_t|^q] ~ Δ^{qH}
            
            **fBM simulation:** Cholesky decomposition of the fBM covariance matrix.
            
            **IV smile:** Monte Carlo pricing of European calls, then Black-Scholes inversion.
            
            **Why rough?** Standard models (GARCH, Heston) assume H = 0.5. Empirical evidence 
            shows H ≈ 0.1, generating steeper short-maturity skew and more realistic 
            volatility clustering.
            """)


        with st.expander("Diebold-Mariano Test (1995)", expanded=False):
            st.latex(r"DM = \frac{\bar{d}}{\sqrt{\widehat{LRV}(d) / T}} \xrightarrow{d} N(0,1)")
            st.markdown("""
            **Loss differential:** d_t = L(σ², ĥ_A) − L(σ², ĥ_B)
            
            **Null hypothesis:** E[d_t] = 0 (equal predictive accuracy)
            
            **HAC variance:** Newey-West estimator with Bartlett kernel
            """)
            st.latex(r"\widehat{LRV} = \hat{\gamma}_0 + 2\sum_{k=1}^{L}\left(1 - \frac{k}{L+1}\right)\hat{\gamma}_k")

        with st.expander("QLIKE Loss Function — Patton (2011)", expanded=False):
            st.latex(r"L_{QLIKE}(\sigma^2, \hat{h}) = \ln(\hat{h}) + \frac{\sigma^2}{\hat{h}}")
            st.markdown("""
            **Why QLIKE?** Patton (2011) proved this is the *only* loss function in the 
            MSE family that produces a consistent ranking of forecasts regardless of 
            the volatility proxy used (squared returns, realized variance, etc.).
            
            This is crucial because we never observe true volatility — we only have 
            noisy proxies. QLIKE is robust to this measurement error.
            """)

        st.markdown("### References")
        st.markdown("""
        1. Bollerslev, T. (1986). "Generalized autoregressive conditional heteroskedasticity." *Journal of Econometrics*, 31(3), 307-327.
        2. Nelson, D.B. (1991). "Conditional heteroskedasticity in asset returns: A new approach." *Econometrica*, 59(2), 347-370.
        3. Glosten, L.R., Jagannathan, R., Runkle, D.E. (1993). "On the relation between the expected value and the volatility of the nominal excess return on stocks." *Journal of Finance*, 48(5), 1779-1801.
        4. Heston, S.L. (1993). "A closed-form solution for options with stochastic volatility with applications to bond and currency options." *Review of Financial Studies*, 6(2), 327-343.
        5. Corsi, F. (2009). "A simple approximate long-memory model of realized volatility." *Journal of Financial Econometrics*, 7(2), 174-196.
        6. Diebold, F.X. & Mariano, R.S. (1995). "Comparing predictive accuracy." *Journal of Business & Economic Statistics*, 13(3), 253-263.
        7. Carr, P. & Madan, D. (1999). "Option valuation using the fast Fourier transform." *Journal of Computational Finance*, 2(4), 61-73.
        8. Hansen, P.R., Lunde, A., Nason, J.M. (2011). "The model confidence set." *Econometrica*, 79(2), 453-497.
        9. Patton, A.J. (2011). "Volatility forecast comparison using imperfect volatility proxies." *Journal of Econometrics*, 160(1), 246-256.
        10. Bayer, C., Friz, P., Gatheral, J. (2016). "Pricing under rough volatility." *Quantitative Finance*, 16(6), 887-904.
        11. Gatheral, J., Jaisson, T., Rosenbaum, M. (2018). "Volatility is rough." *Quantitative Finance*, 18(6), 933-949.
        12. Moreira, A. & Muir, T. (2017). "Volatility-managed portfolios." *Journal of Finance*, 72(4), 1611-1644.
        13. Bollerslev, T., Tauchen, G., Zhou, H. (2009). "Expected stock returns and variance risk premia." *Review of Financial Studies*, 22(11), 4463-4492.
        14. Albrecher, H., Mayer, P., Schoutens, W., Tistaert, J. (2007). "The little Heston trap." *Wilmott Magazine*, Jan 2007, 83-92.
        15. Andersen, L. (2008). "Simple and efficient simulation of the Heston stochastic volatility model." *Journal of Computational Finance*, 11(3), 1-42.
        """)

else:
    st.error("Please check your data configuration and try again.")
