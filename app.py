import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------
# Project path
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# --------------------------------------------------
# Project imports
# --------------------------------------------------

from src.data_loader import (
    load_price_data,
    clean_price_data
)

from src.indicators import (
    simple_moving_average,
    relative_strength_index,
    bollinger_bands,
    rolling_volatility
)

from src.strategies import (
    moving_average_signal,
    rsi_signal,
    buy_and_hold_signal,
    signal_to_position
)

from src.backtest import run_backtest

from src.metrics import (
    compute_all_metrics,
    drawdown_series
)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AAPL Trading Backtester",
    page_icon="📈",
    layout="wide"
)


# --------------------------------------------------
# Styling
# --------------------------------------------------

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# Load data
# --------------------------------------------------

DATA_PATH = ROOT_DIR / "data" / "AAPL.csv"


@st.cache_data
def load_data():

    df = load_price_data(DATA_PATH)
    df = clean_price_data(df)

    return df


df = load_data()


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def format_percent(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2%}"


def format_number(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.2f}"


def run_selected_strategy(
    prices,
    strategy_name,
    short_window,
    long_window,
    rsi_window,
    oversold,
    overbought,
    transaction_cost
):

    if strategy_name == "Moving Average":

        signal = moving_average_signal(
            prices,
            short_window,
            long_window
        )

    elif strategy_name == "RSI Mean Reversion":

        signal = rsi_signal(
            prices,
            rsi_window,
            oversold,
            overbought
        )

    else:

        signal = buy_and_hold_signal(
            prices
        )

    position = signal_to_position(signal)

    bt = run_backtest(
        prices,
        position,
        transaction_cost
    )

    return signal, position, bt


# --------------------------------------------------
# Current signal and signal-strength helper
# --------------------------------------------------

def get_current_signal(
    prices, strategy_name, short_window, long_window, rsi_window, oversold, overbought
):
    """Return an explainable current signal and indicator-agreement score.

    SELL / EXIT means closing a long position; this project does not short.
    The confidence score is a heuristic agreement score, not a probability.
    """
    latest_price = prices.iloc[-1]
    sma_short = simple_moving_average(prices, short_window).iloc[-1]
    sma_long = simple_moving_average(prices, long_window).iloc[-1]
    sma_200 = simple_moving_average(prices, 200).iloc[-1]
    rsi_value = relative_strength_index(prices, rsi_window).iloc[-1]

    if strategy_name == "Moving Average":
        if sma_short > sma_long:
            signal = "BUY"
            reason = f"{short_window}-day SMA is above the {long_window}-day SMA."
        else:
            signal = "SELL / EXIT"
            reason = f"{short_window}-day SMA is below the {long_window}-day SMA."
    elif strategy_name == "RSI Mean Reversion":
        if rsi_value < oversold:
            signal = "BUY"
            reason = f"RSI ({rsi_value:.1f}) is below the oversold threshold ({oversold})."
        elif rsi_value > overbought:
            signal = "SELL / EXIT"
            reason = f"RSI ({rsi_value:.1f}) is above the overbought threshold ({overbought})."
        else:
            signal = "HOLD"
            reason = f"RSI ({rsi_value:.1f}) is between the entry and exit thresholds."
    else:
        signal = "BUY / HOLD"
        reason = "Buy & Hold is a benchmark that remains invested."

    votes = []
    if not pd.isna(sma_short) and not pd.isna(sma_long):
        votes.append(1 if sma_short > sma_long else -1)
    if not pd.isna(sma_200):
        votes.append(1 if latest_price > sma_200 else -1)
    if not pd.isna(rsi_value):
        if rsi_value < oversold:
            votes.append(1)
        elif rsi_value > overbought:
            votes.append(-1)
        else:
            votes.append(0)

    if strategy_name == "Buy & Hold":
        confidence = None
        strength = "Benchmark"
    else:
        if signal == "BUY":
            aligned = sum(v > 0 for v in votes)
        elif signal == "SELL / EXIT":
            aligned = sum(v < 0 for v in votes)
        else:
            aligned = sum(v == 0 for v in votes)
        confidence = round(100 * aligned / len(votes)) if votes else 0
        strength = "Strong" if confidence >= 67 else "Moderate" if confidence >= 34 else "Weak"

    return {
        "signal": signal, "confidence": confidence, "strength": strength,
        "reason": reason, "rsi": rsi_value, "sma_short": sma_short,
        "sma_long": sma_long, "sma_200": sma_200
    }

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("Backtest Settings")

st.sidebar.caption(
    "Adjust the strategy assumptions and date range."
)

st.sidebar.subheader("Date Range")

min_date = df.index.min().date()
max_date = df.index.max().date()

start_date, end_date = st.sidebar.date_input(
    "Testing period",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

st.sidebar.subheader("Strategy")

strategy_name = st.sidebar.selectbox(
    "Strategy",
    [
        "Moving Average",
        "RSI Mean Reversion",
        "Buy & Hold"
    ]
)

st.sidebar.subheader("Parameters")

short_window = st.sidebar.number_input(
    "Short SMA",
    min_value=5,
    max_value=100,
    value=20,
    step=5
)

long_window = st.sidebar.number_input(
    "Long SMA",
    min_value=20,
    max_value=300,
    value=50,
    step=10
)

rsi_window = st.sidebar.number_input(
    "RSI Window",
    min_value=5,
    max_value=50,
    value=14,
    step=1
)

oversold = st.sidebar.slider(
    "RSI Oversold",
    min_value=10,
    max_value=50,
    value=30
)

overbought = st.sidebar.slider(
    "RSI Overbought",
    min_value=50,
    max_value=90,
    value=70
)

transaction_cost = st.sidebar.number_input(
    "Transaction Cost (%)",
    min_value=0.0,
    max_value=1.0,
    value=0.05,
    step=0.01
)

transaction_cost_decimal = (
    transaction_cost / 100
)


# --------------------------------------------------
# Filter data
# --------------------------------------------------

filtered_df = df.loc[
    str(start_date):str(end_date)
].copy()


if len(filtered_df) < 100:

    st.error(
        "Please select a longer testing period."
    )

    st.stop()


prices = filtered_df["Close"]


# --------------------------------------------------
# Calculate indicators
# --------------------------------------------------

filtered_df["SMA_20"] = simple_moving_average(
    prices,
    20
)

filtered_df["SMA_50"] = simple_moving_average(
    prices,
    50
)

filtered_df["SMA_200"] = simple_moving_average(
    prices,
    200
)

filtered_df["RSI"] = relative_strength_index(
    prices,
    14
)

(
    filtered_df["BB_Middle"],
    filtered_df["BB_Upper"],
    filtered_df["BB_Lower"]
) = bollinger_bands(
    prices,
    20,
    2
)

filtered_df["Rolling_Volatility"] = (
    rolling_volatility(
        prices.pct_change(),
        21
    )
)


# --------------------------------------------------
# Run selected strategy
# --------------------------------------------------

signal, position, backtest = run_selected_strategy(
    prices,
    strategy_name,
    short_window,
    long_window,
    rsi_window,
    oversold,
    overbought,
    transaction_cost_decimal
)


# --------------------------------------------------
# Metrics
# --------------------------------------------------

metrics = compute_all_metrics(
    backtest,
    strategy_name
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title(
    "AAPL Trading Strategy Backtester"
)

st.caption(
    "Historical strategy analysis using real Apple daily market data."
)


# --------------------------------------------------
# Overview metrics
# --------------------------------------------------

latest_price = prices.iloc[-1]

total_return = metrics["Total Return"]

annual_return = metrics["Annualized Return"]

volatility = metrics["Annualized Volatility"]

sharpe = metrics["Sharpe Ratio"]

drawdown = metrics["Max Drawdown"]


col1, col2, col3, col4, col5 = st.columns(5)

with col1:

    st.metric(
        "AAPL Price",
        f"${latest_price:.2f}"
    )

with col2:

    st.metric(
        "Total Return",
        format_percent(total_return)
    )

with col3:

    st.metric(
        "Annualized Return",
        format_percent(annual_return)
    )

with col4:

    st.metric(
        "Sharpe Ratio",
        format_number(sharpe)
    )

with col5:

    st.metric(
        "Max Drawdown",
        format_percent(drawdown)
    )


# --------------------------------------------------
# Current trading signal
# --------------------------------------------------

current_signal = get_current_signal(
    prices, strategy_name, short_window, long_window, rsi_window, oversold, overbought
)

st.subheader("Current Strategy Signal")
signal_col1, signal_col2, signal_col3, signal_col4 = st.columns(4)

with signal_col1:
    st.metric("Signal", current_signal["signal"])
with signal_col2:
    st.metric("Confidence", "N/A" if current_signal["confidence"] is None else f"{current_signal['confidence']}%")
with signal_col3:
    st.metric("Signal Strength", current_signal["strength"])
with signal_col4:
    st.metric("Current RSI", f"{current_signal['rsi']:.1f}" if not pd.isna(current_signal["rsi"]) else "N/A")

st.info(
    f"**Reason:** {current_signal['reason']} "
    "Confidence is an indicator-agreement score, not a probability that the trade will be profitable. "
    "SELL / EXIT means closing a long position; the backtester does not short the stock."
)


# --------------------------------------------------
# Tabs
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Market Overview",
        "Technical Analysis",
        "Backtest",
        "Risk Analysis"
    ]
)


# ==================================================
# TAB 1 — MARKET OVERVIEW
# ==================================================

with tab1:

    st.subheader("AAPL Price History")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["Close"],
            mode="lines",
            name="AAPL Close"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["SMA_20"],
            mode="lines",
            name="20-Day SMA"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["SMA_50"],
            mode="lines",
            name="50-Day SMA"
        )
    )

    fig.update_layout(
        height=500,
        xaxis_title="Date",
        yaxis_title="Price ($)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.subheader("Market Statistics")

    stats_col1, stats_col2, stats_col3, stats_col4 = (
        st.columns(4)
    )

    daily_returns = prices.pct_change()

    with stats_col1:

        st.metric(
            "Trading Days",
            f"{len(filtered_df):,}"
        )

    with stats_col2:

        st.metric(
            "Average Daily Return",
            format_percent(
                daily_returns.mean()
            )
        )

    with stats_col3:

        st.metric(
            "Annualized Volatility",
            format_percent(
                daily_returns.std() * np.sqrt(252)
            )
        )

    with stats_col4:

        st.metric(
            "Period High",
            f"${prices.max():.2f}"
        )


# ==================================================
# TAB 2 — TECHNICAL ANALYSIS
# ==================================================

with tab2:

    st.subheader("Moving Average Analysis")

    fig_ma = go.Figure()

    fig_ma.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["Close"],
            name="Close",
            mode="lines"
        )
    )

    fig_ma.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["SMA_20"],
            name="20 SMA",
            mode="lines"
        )
    )

    fig_ma.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["SMA_50"],
            name="50 SMA",
            mode="lines"
        )
    )

    fig_ma.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["SMA_200"],
            name="200 SMA",
            mode="lines"
        )
    )

    fig_ma.update_layout(
        height=500,
        xaxis_title="Date",
        yaxis_title="Price ($)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_ma,
        use_container_width=True
    )


    st.subheader("RSI")

    fig_rsi = go.Figure()

    fig_rsi.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["RSI"],
            mode="lines",
            name="RSI"
        )
    )

    fig_rsi.add_hline(
        y=30,
        line_dash="dash",
        annotation_text="Oversold"
    )

    fig_rsi.add_hline(
        y=70,
        line_dash="dash",
        annotation_text="Overbought"
    )

    fig_rsi.update_layout(
        height=350,
        yaxis_title="RSI",
        yaxis_range=[0, 100],
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_rsi,
        use_container_width=True
    )


    st.subheader("Bollinger Bands")

    fig_bb = go.Figure()

    fig_bb.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["Close"],
            name="Close"
        )
    )

    fig_bb.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["BB_Upper"],
            name="Upper Band",
            mode="lines"
        )
    )

    fig_bb.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["BB_Lower"],
            name="Lower Band",
            mode="lines"
        )
    )

    fig_bb.update_layout(
        height=450,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_bb,
        use_container_width=True
    )


# ==================================================
# TAB 3 — BACKTEST
# ==================================================

with tab3:

    st.subheader(
        f"{strategy_name} Backtest"
    )

    # ----------------------------------------------
    # Portfolio value
    # ----------------------------------------------

    fig_portfolio = go.Figure()

    fig_portfolio.add_trace(
        go.Scatter(
            x=backtest.index,
            y=backtest["portfolio_value"] * 100000,
            mode="lines",
            name=strategy_name
        )
    )

    fig_portfolio.update_layout(
        height=500,
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_portfolio,
        use_container_width=True
    )


    # ----------------------------------------------
    # Position chart
    # ----------------------------------------------

    st.subheader("Position Over Time")

    fig_position = go.Figure()

    fig_position.add_trace(
        go.Scatter(
            x=backtest.index,
            y=backtest["position"],
            mode="lines",
            name="Position"
        )
    )

    fig_position.update_layout(
        height=250,
        yaxis_title="Position",
        yaxis=dict(
            tickmode="array",
            tickvals=[0, 1],
            ticktext=["Out", "Long"]
        ),
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_position,
        use_container_width=True
    )


    # ----------------------------------------------
    # Trade statistics
    # ----------------------------------------------

    st.subheader("Strategy Statistics")

    metric_col1, metric_col2, metric_col3, metric_col4 = (
        st.columns(4)
    )

    with metric_col1:

        st.metric(
            "Trades",
            metrics["Num Trades"]
        )

    with metric_col2:

        st.metric(
            "Winning Trades",
            metrics["Winning Trades"]
        )

    with metric_col3:

        st.metric(
            "Losing Trades",
            metrics["Losing Trades"]
        )

    with metric_col4:

        st.metric(
            "Win Rate",
            format_percent(
                metrics["Win Rate"]
            )
        )


# ==================================================
# TAB 4 — RISK ANALYSIS
# ==================================================

with tab4:

    st.subheader("Drawdown")

    drawdown = drawdown_series(
        backtest["portfolio_value"]
    )

    fig_dd = go.Figure()

    fig_dd.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown * 100,
            mode="lines",
            name="Drawdown"
        )
    )

    fig_dd.update_layout(
        height=400,
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_dd,
        use_container_width=True
    )


    st.subheader("Rolling Volatility")

    fig_vol = go.Figure()

    fig_vol.add_trace(
        go.Scatter(
            x=filtered_df.index,
            y=filtered_df["Rolling_Volatility"] * 100,
            mode="lines",
            name="21-Day Rolling Volatility"
        )
    )

    fig_vol.update_layout(
        height=400,
        xaxis_title="Date",
        yaxis_title="Annualized Volatility (%)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_vol,
        use_container_width=True
    )


    st.subheader("Risk Metrics")

    risk_table = pd.DataFrame({
        "Metric": [
            "Annualized Return",
            "Annualized Volatility",
            "Sharpe Ratio",
            "Maximum Drawdown",
            "Number of Trades",
            "Win Rate"
        ],
        "Value": [
            format_percent(metrics["Annualized Return"]),
            format_percent(metrics["Annualized Volatility"]),
            format_number(metrics["Sharpe Ratio"]),
            format_percent(metrics["Max Drawdown"]),
            metrics["Num Trades"],
            format_percent(metrics["Win Rate"])
        ]
    })

    st.dataframe(
        risk_table,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "This dashboard evaluates historical trading rules on AAPL data. "
    "Backtest results are historical simulations and are not forecasts."
)