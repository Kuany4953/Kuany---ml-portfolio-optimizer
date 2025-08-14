# --- ML-Enhanced Portfolio Tool (MPT + HRP + Black–Litterman) ---
# Run with:  python -m streamlit run streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns  # visualization helper
import matplotlib.pyplot as plt

from src.data_pipeline import parse_tickers, fetch_prices, validate_tickers, compute_returns
from src.ml import predict_expected_returns
from src.optimizer import mean_variance_opt, efficient_frontier, hrp_weights, black_litterman
from src.backtest import monthly_rebalance_backtest
from src.utils import annualize_return, to_percent

# -------------------- UI CONFIG --------------------
st.set_page_config(page_title="Kuany Kuany  - ML-Enhanced Portfolio Tool",  layout="wide")

# --- Sidebar Inputs ---
st.sidebar.title("⚙️ Controls")
raw = st.sidebar.text_area(
    "Enter tickers (comma/space/newline separated):",
    value="AAPL, MSFT, NVDA, AMZN, GOOGL",
    height=100
)
start = st.sidebar.date_input("Start date", pd.to_datetime("2018-01-01"))
end   = st.sidebar.date_input("End date", pd.to_datetime("today"))
interval = st.sidebar.selectbox("Interval", ["1d", "1wk"], index=0)
rf_annual = st.sidebar.number_input("Risk-free rate (annual, %)", value=4.0, step=0.25) / 100.0
wmin = st.sidebar.slider("Min weight", 0.0, 0.5, 0.0, 0.05)
wmax = st.sidebar.slider("Max weight", 0.1, 1.0, 1.0, 0.05)
if wmax < wmin:
    st.error("⚠️ Max weight must be greater than or equal to Min weight.")
    st.stop()

method = st.sidebar.selectbox("Optimization Method", ["MPT", "HRP", "Black–Litterman"])

# MPT objective controls
objective = st.sidebar.selectbox("MPT Objective", ["max_sharpe", "min_vol", "target_return"], index=0)
target_ret_inp = st.sidebar.number_input("Target return (annual, %)", value=10.0, step=1.0) / 100.0

# BL controls
with st.sidebar.expander("Black–Litterman Settings"):
    tau = st.number_input("tau (prior uncertainty)", value=0.05, step=0.01, min_value=0.0)
    delta = st.number_input("delta (risk aversion)", value=2.5, step=0.1, min_value=0.1)
    omega_scale = st.number_input("Omega scale (view uncertainty, %)", value=2.0, step=0.5, min_value=0.1) / 100.0
    st.caption("Use tilts below (in %) to express simple absolute-return views per asset.")

do_backtest = st.sidebar.checkbox(
    "Quick backtest (MPT Max Sharpe, monthly rebalance)",
    value=False
)

tickers = parse_tickers(raw)

st.markdown("# ML-Enhanced Portfolio Construction Tool")
st.caption("Free-form tickers • HRP • Black–Litterman • ML expected returns • Efficient frontier")

# -------------------- DATA --------------------
# Validate & fetch
with st.spinner("Validating tickers..."):
    good, bad = validate_tickers(tickers)

col1, col2 = st.columns([2,1])
with col1:
    if good:
        st.success(f"Using {len(good)} valid tickers: {', '.join(good)}")
    else:
        st.error("No valid tickers detected. Please enter listed symbols (e.g., AAPL, MSFT).")
with col2:
    if bad:
        st.warning(f"Ignored invalid/unavailable: {', '.join(bad)}")
if not good:
    st.stop()

with st.spinner("Downloading prices..."):
    prices = fetch_prices(good, start=str(start), end=str(end), interval=interval)
if prices.empty or prices.shape[1] < 2:
    st.error("Not enough valid price data. Try different dates or symbols.")
    st.stop()
returns = compute_returns(prices)

# -------------------- VIS: PRICE & CORR --------------------
st.subheader("Price History")
sel = st.multiselect("Show subset (optional)", good, default=good)
px_fig = px.line(prices[sel], title="Adjusted Close Prices")
st.plotly_chart(px_fig, use_container_width=True)

st.subheader("Correlation (daily returns)")
corr = returns[sel].corr()
fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(corr, ax=ax, annot=False, cmap="viridis")
st.pyplot(fig, clear_figure=True)

# -------------------- ML RETURNS --------------------
st.subheader(" ML Expected Annual Returns (next month horizon, annualized)")
with st.spinner("Training small Ridge models per asset..."):
    mu_ml_month = predict_expected_returns(prices[sel])
if mu_ml_month.empty:
    st.warning("Not enough data to produce ML signals. Falling back to historical means.")
    mu_ann = annualize_return(returns[sel])
else:
    # convert monthly expectation to annualized approximation
    mu_ann = (1 + mu_ml_month).pow(12) - 1
    # blend with historical mean to stabilize
    hist_mu = annualize_return(returns[sel])
    mu_ann = 0.6 * mu_ann.reindex(hist_mu.index).fillna(hist_mu) + 0.4 * hist_mu

st.dataframe(
    pd.DataFrame({"Expected Return (ann %)": to_percent(mu_ann)})
    .sort_values("Expected Return (ann %)", ascending=False)
)

cov_ann = returns[sel].cov() * 252

# -------------------- BLACK–LITTERMAN TILTS --------------------
tilts = {}
if method == "Black–Litterman":
    st.subheader("Black–Litterman: Optional Tilts (absolute views, in % annual)")
    cols = st.columns(max(1, min(4, len(sel))))
    for i, t in enumerate(sel):
        with cols[i % len(cols)]:
            tilts[t] = st.number_input(f"{t} tilt", value=0.0, step=0.5, format="%.2f")

# -------------------- OPTIMIZATION --------------------
st.subheader(" Portfolio Optimization")
if method == "MPT":
    if objective == "target_return":
        w = mean_variance_opt(
            mu_ann, cov_ann, rf=rf_annual, wmin=wmin, wmax=wmax,
            objective=objective, target_ret=target_ret_inp
        )
    else:
        w = mean_variance_opt(
            mu_ann, cov_ann, rf=rf_annual, wmin=wmin, wmax=wmax,
            objective=objective
        )
elif method == "HRP":
    w = hrp_weights(cov_ann)
    # respect bounds by clipping then renormalizing
    w = w.clip(lower=wmin, upper=wmax)
    w = w / w.sum()
else:  # Black–Litterman
    # Market-implied prior via equilibrium: pi = delta * Sigma * w_mkt
    w_mkt = pd.Series(1.0 / len(sel), index=sel)  # equal-weights proxy
    pi = delta * (cov_ann @ w_mkt)

    # Views: absolute per-asset tilts; use identity rows for provided assets
    view_assets = [t for t, v in tilts.items() if abs(v) > 1e-9]
    if len(view_assets) == 0:
        P = np.eye(len(sel))
        Q = pi.values
        omega = None
    else:
        idx_map = {t: i for i, t in enumerate(sel)}

        
    