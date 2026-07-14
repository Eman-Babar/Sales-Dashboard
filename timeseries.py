import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# =====================================================
# PHASE 3 — TIME-SERIES ANALYSIS
# =====================================================


# ─────────────────────────────────────────────
# 1. Prepare Daily Time-Series
# ─────────────────────────────────────────────
def prepare_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts the DataFrame into a daily time series.
    Fill missing dates with zero.
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    daily = df.groupby("Date").agg(
        Revenue=("Revenue", "sum"),
        Orders=("Order_ID", "count"),
        Avg_Price=("Price", "mean"),
        Total_Qty=("Quantity", "sum")
    ).reset_index()

    # Missing dates fill
    full_range = pd.date_range(
        daily["Date"].min(),
        daily["Date"].max(),
        freq="D"
    )

    daily = (
        daily.set_index("Date")
        .reindex(full_range, fill_value=0)
        .rename_axis("Date")
        .reset_index()
    )

    return daily


# ─────────────────────────────────────────────
# 2. Trend + Moving Averages
# ─────────────────────────────────────────────
def plot_trend(daily: pd.DataFrame):

    st.markdown("### 📈 Revenue Trend + Moving Averages")

    daily = daily.copy()

    n = len(daily)

    w3 = min(3, n)
    w7 = min(7, n)

    daily["MA3"] = (
        daily["Revenue"]
        .rolling(window=w3, min_periods=1)
        .mean()
        .round(2)
    )

    daily["MA7"] = (
        daily["Revenue"]
        .rolling(window=w7, min_periods=1)
        .mean()
        .round(2)
    )

    daily["EMA"] = (
        daily["Revenue"]
        .ewm(span=min(7, n), adjust=False)
        .mean()
        .round(2)
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=daily["Date"],
        y=daily["Revenue"],
        name="Daily Revenue",
        marker_color="rgba(99,102,241,0.4)",
        hovertemplate="Date: %{x}<br>Revenue: PKR %{y:,.0f}<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=daily["Date"],
        y=daily["MA3"],
        name=f"MA ({w3}d)",
        line=dict(color="#f59e0b", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=daily["Date"],
        y=daily["MA7"],
        name=f"MA ({w7}d)",
        line=dict(color="#ef4444", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=daily["Date"],
        y=daily["EMA"],
        name="EMA",
        line=dict(color="#10b981", width=2, dash="dot")
    ))

    fig.update_layout(
        title="Revenue Trend with Moving Averages",
        xaxis_title="Date",
        yaxis_title="Revenue (PKR)",
        hovermode="x unified",
        height=420,
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "📈 Peak Revenue",
        f"PKR {daily['Revenue'].max():,.0f}",
        daily['Date'][daily['Revenue'].idxmax()].strftime("%b %d")
    )

    col2.metric(
        "📉 Lowest Revenue",
        f"PKR {daily['Revenue'].min():,.0f}"
    )

    col3.metric(
        "📊 Avg Daily Rev",
        f"PKR {daily['Revenue'].mean():,.0f}"
    )

    col4.metric(
        "📅 Total Days",
        len(daily)
    )


# ─────────────────────────────────────────────
# 3. Trend Decomposition
# ─────────────────────────────────────────────
def plot_decomposition(daily: pd.DataFrame):

    st.markdown("### 🔬 Trend Decomposition")

    n = len(daily)

    if n < 4:
        st.info("ℹ️ For decomposition minimum 4 data points required.")
        return

    daily = daily.copy()

    window = min(3, n)

    daily["Trend"] = (
        daily["Revenue"]
        .rolling(window=window, min_periods=1, center=True)
        .mean()
    )

    daily["Residual"] = daily["Revenue"] - daily["Trend"]

    if n >= 7:

        daily["DayOfWeek"] = daily["Date"].dt.dayofweek

        dow_avg = (
            daily.groupby("DayOfWeek")["Residual"]
            .transform("mean")
        )

        daily["Seasonal"] = dow_avg

        daily["Residual_Final"] = (
            daily["Residual"] - daily["Seasonal"]
        )

        show_seasonal = True

    else:

        daily["Seasonal"] = 0
        daily["Residual_Final"] = daily["Residual"]

        show_seasonal = False

    rows = 4 if show_seasonal else 3

    titles = (
        ["📊 Observed", "📈 Trend", "🔁 Seasonal", "⚡ Residual"]
        if show_seasonal
        else ["📊 Observed", "📈 Trend", "⚡ Residual"]
    )

    fig = make_subplots(
        rows=rows,
        cols=1,
        subplot_titles=titles,
        shared_xaxes=True
    )

    fig.add_trace(
        go.Scatter(
            x=daily["Date"],
            y=daily["Revenue"],
            line=dict(color="#6366f1"),
            name="Observed"
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=daily["Date"],
            y=daily["Trend"],
            line=dict(color="#f59e0b", width=2),
            name="Trend"
        ),
        row=2,
        col=1
    )

    if show_seasonal:

        fig.add_trace(
            go.Bar(
                x=daily["Date"],
                y=daily["Seasonal"],
                marker_color="#10b981",
                name="Seasonal"
            ),
            row=3,
            col=1
        )

        fig.add_trace(
            go.Bar(
                x=daily["Date"],
                y=daily["Residual_Final"],
                marker_color="#ef4444",
                name="Residual"
            ),
            row=4,
            col=1
        )

    else:

        fig.add_trace(
            go.Bar(
                x=daily["Date"],
                y=daily["Residual_Final"],
                marker_color="#ef4444",
                name="Residual"
            ),
            row=3,
            col=1
        )

    fig.update_layout(
        height=600,
        title="Time-Series Decomposition",
        showlegend=False,
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    if not show_seasonal:
        st.caption("ℹ️ 7+ days required for seasonal component")


# ─────────────────────────────────────────────
# 4. Growth Rate Analysis
# ─────────────────────────────────────────────
def plot_growth_rate(daily: pd.DataFrame):

    st.markdown("### 📊 Growth Rate Analysis")

    daily = daily.copy()

    daily["Growth"] = (
        daily["Revenue"]
        .pct_change()
        .fillna(0) * 100
    )

    fig = go.Figure()

    colors = [
        "#22c55e" if g >= 0 else "#ef4444"
        for g in daily["Growth"]
    ]

    fig.add_trace(go.Bar(
        x=daily["Date"],
        y=daily["Growth"],
        marker_color=colors,
        name="Daily Growth %",
        hovertemplate="Date: %{x}<br>Growth: %{y:.1f}%<extra></extra>"
    ))

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray",
        opacity=0.5
    )

    fig.update_layout(
        title="Day-over-Day Revenue Growth Rate (%)",
        xaxis_title="Date",
        yaxis_title="Growth (%)",
        height=380
    )

    st.plotly_chart(fig, use_container_width=True)

    avg_growth = daily["Growth"].mean()

    positive_days = (daily["Growth"] > 0).sum()

    negative_days = (daily["Growth"] < 0).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "📈 Avg Growth Rate",
        f"{avg_growth:.1f}%"
    )

    col2.metric(
        "✅ Positive Days",
        positive_days
    )

    col3.metric(
        "❌ Negative Days",
        negative_days
    )


# ─────────────────────────────────────────────
# 5. Forecast
# ─────────────────────────────────────────────
def plot_forecast(daily: pd.DataFrame):

    st.markdown("### 🔮 Revenue Forecast (Next 7 Days)")

    daily = daily.copy()

    daily["Date"] = pd.to_datetime(
        daily["Date"],
        errors="coerce"
    )

    n = len(daily)

    if n < 3:
        st.info("ℹ️ At least 3 data points required.")
        return

    days_ahead = st.slider(
        "How many days ahead to forecast?",
        min_value=3,
        max_value=30,
        value=7
    )

    daily["Day_Index"] = np.arange(len(daily))

    # Linear Regression
    x = daily["Day_Index"].values
    y = daily["Revenue"].values

    coeffs = np.polyfit(x, y, deg=1)

    poly_fn = np.poly1d(coeffs)

    future_idx = np.arange(n, n + days_ahead)

    future_dates = pd.date_range(
        daily["Date"].max() + pd.Timedelta(days=1),
        periods=days_ahead
    )

    linear_pred = poly_fn(future_idx)

    linear_pred = np.maximum(linear_pred, 0)

    # EMA Forecast
    alpha = 0.3

    ema_vals = [y[0]]

    for val in y[1:]:
        ema_vals.append(
            alpha * val + (1 - alpha) * ema_vals[-1]
        )

    last_ema = ema_vals[-1]

    exp_pred = np.array([last_ema] * days_ahead)

    # Confidence interval
    residuals = y - poly_fn(x)

    std_err = residuals.std()

    upper = linear_pred + 1.5 * std_err

    lower_ci = np.maximum(
        linear_pred - 1.5 * std_err,
        0
    )

    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=daily["Date"],
        y=daily["Revenue"],
        name="Historical",
        line=dict(color="#6366f1", width=2),
        hovertemplate="Date: %{x}<br>Revenue: PKR %{y:,.0f}<extra></extra>"
    ))

    # Confidence Band
    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=list(upper) + list(lower_ci[::-1]),
        fill="toself",
        fillcolor="rgba(239,68,68,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Confidence Interval"
    ))

    # Linear Forecast
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=linear_pred,
        name="Linear Forecast",
        line=dict(color="#ef4444", width=2, dash="dash"),
        hovertemplate="Date: %{x}<br>Forecast: PKR %{y:,.0f}<extra></extra>"
    ))

    # EMA Forecast
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=exp_pred,
        name="EMA Forecast",
        line=dict(color="#10b981", width=2, dash="dot"),
        hovertemplate="Date: %{x}<br>EMA Forecast: PKR %{y:,.0f}<extra></extra>"
    ))

    # SAFE Forecast Divider Line
    forecast_start = daily["Date"].max()

    fig.add_shape(
        type="line",
        x0=forecast_start,
        x1=forecast_start,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(
            color="gray",
            width=2,
            dash="dot"
        )
    )

    fig.add_annotation(
        x=forecast_start,
        y=1,
        yref="paper",
        text="Forecast Start",
        showarrow=False,
        yshift=10
    )

    fig.update_layout(
        title=f"Revenue Forecast - Next {days_ahead} Days",
        xaxis_title="Date",
        yaxis_title="Revenue (PKR)",
        height=440,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    # Forecast Table
    forecast_df = pd.DataFrame({
        "Date": future_dates.strftime("%Y-%m-%d"),
        "Linear Forecast": linear_pred.round(0).astype(int),
        "EMA Forecast": exp_pred.round(0).astype(int),
        "Upper Bound": upper.round(0).astype(int),
        "Lower Bound": lower_ci.round(0).astype(int),
    })

    with st.expander("📋 Forecast Table"):
        st.dataframe(
            forecast_df,
            use_container_width=True
        )

    total_linear = linear_pred.sum()

    total_ema = exp_pred.sum()

    col1, col2 = st.columns(2)

    col1.metric(
        f"📈 Linear Forecast ({days_ahead}d total)",
        f"PKR {total_linear:,.0f}"
    )

    col2.metric(
        f"📊 EMA Forecast ({days_ahead}d total)",
        f"PKR {total_ema:,.0f}"
    )


# ─────────────────────────────────────────────
# 6. Category Trend
# ─────────────────────────────────────────────
def plot_category_trend(df: pd.DataFrame):

    st.markdown("### 🏷️ Category-wise Revenue Trend")

    df = df.copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    cat_daily = (
        df.groupby(["Date", "Category"])["Revenue"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        cat_daily,
        x="Date",
        y="Revenue",
        color="Category",
        markers=True,
        title="Revenue Trend by Category",
        color_discrete_sequence=px.colors.qualitative.Set2
    )

    fig.update_layout(
        height=400,
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    cat_daily_sorted = cat_daily.sort_values("Date")

    cat_daily_sorted["Cumulative"] = (
        cat_daily_sorted.groupby("Category")["Revenue"]
        .cumsum()
    )

    fig2 = px.area(
        cat_daily_sorted,
        x="Date",
        y="Cumulative",
        color="Category",
        title="Cumulative Revenue by Category",
        color_discrete_sequence=px.colors.qualitative.Set2
    )

    fig2.update_layout(
        height=380,
        hovermode="x unified"
    )

    st.plotly_chart(fig2, use_container_width=True)


# ─────────────────────────────────────────────
# 7. Main Runner
# ─────────────────────────────────────────────
def run_timeseries(df: pd.DataFrame):

    st.markdown("## 📈 Phase 3 - Time-Series Analysis")

    if df.empty:
        st.warning("⚠️ First upload CSV file")
        st.stop()

    if len(df) < 3:
        st.warning("⚠️ Minimum 3 records required.")
        st.stop()

    daily = prepare_timeseries(df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Trend",
        "🔬 Decomposition",
        "📊 Growth Rate",
        "🔮 Forecast",
        "🏷️ Category Trend"
    ])

    with tab1:
        plot_trend(daily)

    with tab2:
        plot_decomposition(daily)

    with tab3:
        plot_growth_rate(daily)

    with tab4:
        plot_forecast(daily)

    with tab5:
        plot_category_trend(df)