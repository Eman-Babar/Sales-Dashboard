import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# =====================================================
# PHASE 2 — EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================


# ─────────────────────────────────────────────
# 1. Distribution Analysis
# ─────────────────────────────────────────────
def plot_revenue_distribution(df: pd.DataFrame):
    st.markdown("### 📊 Revenue Distribution")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df, x="Revenue", nbins=20,
            title="Revenue Distribution (Histogram)",
            color_discrete_sequence=["#6366f1"],
            marginal="box"
        )
        fig.update_layout(bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.box(
            df, x="Category", y="Revenue",
            title="Revenue by Category (Box Plot)",
            color="Category",
            points="all"
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Stats table
    st.markdown("#### 📋 Descriptive Statistics")
    desc = df[["Quantity", "Price", "Revenue"]].describe().round(2)
    st.dataframe(desc, use_container_width=True)


# ─────────────────────────────────────────────
# 2. Correlation Heatmap
# ─────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame):
    st.markdown("### 🔥 Correlation Heatmap")

    numeric_df = df[["Quantity", "Price", "Revenue"]].copy()
    corr = numeric_df.corr().round(2)

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdBu",
        zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont={"size": 16},
        hoverongaps=False
    ))

    fig.update_layout(
        title="Correlation Matrix — Quantity, Price, Revenue",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    # Interpretation
    r_qp = corr.loc["Quantity", "Price"]
    r_qr = corr.loc["Quantity", "Revenue"]
    r_pr = corr.loc["Price", "Revenue"]

    st.markdown("#### 🔍 Interpretation")
    col1, col2, col3 = st.columns(3)
    col1.metric("Qty ↔ Price",   f"{r_qp:.2f}", help="Positive = more quantity, more price")
    col2.metric("Qty ↔ Revenue", f"{r_qr:.2f}", help="Positive = more quantity, more revenue")
    col3.metric("Price ↔ Revenue", f"{r_pr:.2f}", help="Positive = more price, more revenue")


# ─────────────────────────────────────────────
# 3. Category Analysis
# ─────────────────────────────────────────────
def plot_category_analysis(df: pd.DataFrame):
    st.markdown("### 🏷️ Category Analysis")

    cat_df = df.groupby("Category").agg(
        Total_Revenue=("Revenue", "sum"),
        Total_Orders=("Order_ID", "count"),
        Avg_Price=("Price", "mean"),
        Avg_Quantity=("Quantity", "mean")
    ).reset_index().round(2)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            cat_df, names="Category", values="Total_Revenue",
            title="Revenue Share by Category",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(
            cat_df, x="Category", y="Total_Orders",
            title="Orders Count by Category",
            color="Category",
            text_auto=True,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### 📋 Category Summary Table")
    st.dataframe(cat_df, use_container_width=True)


# ─────────────────────────────────────────────
# 4. Product Analysis
# ─────────────────────────────────────────────
def plot_product_analysis(df: pd.DataFrame):
    st.markdown("### 🏆 Product Analysis")

    prod_df = df.groupby("Product_Name").agg(
        Total_Revenue=("Revenue", "sum"),
        Total_Quantity=("Quantity", "sum"),
        Avg_Price=("Price", "mean"),
        Orders=("Order_ID", "count")
    ).reset_index().sort_values("Total_Revenue", ascending=False)

    col1, col2 = st.columns(2)

    with col1:
        top_n = min(10, len(prod_df))
        fig = px.bar(
            prod_df.head(top_n),
            x="Total_Revenue", y="Product_Name",
            orientation="h",
            title=f"Top {top_n} Products by Revenue",
            color="Total_Revenue",
            color_continuous_scale="Viridis",
            text_auto=True
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.scatter(
            prod_df,
            x="Avg_Price", y="Total_Quantity",
            size="Total_Revenue",
            color="Product_Name",
            title="Price vs Quantity (bubble = Revenue)",
            hover_name="Product_Name",
            size_max=60
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Best & Worst
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("🥇 Best Product (Revenue)",  prod_df.iloc[0]["Product_Name"])
    col2.metric("📦 Most Sold (Qty)",
                prod_df.sort_values("Total_Quantity", ascending=False).iloc[0]["Product_Name"])
    col3.metric("💸 Highest Avg Price",
                prod_df.sort_values("Avg_Price", ascending=False).iloc[0]["Product_Name"])


# ─────────────────────────────────────────────
# 5. Outlier Detection Visualization
# ─────────────────────────────────────────────
def plot_outliers(df: pd.DataFrame):
    st.markdown("### ⚠️ Outlier Detection (IQR Method)")

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Quantity", "Price", "Revenue"])

    for i, col in enumerate(["Quantity", "Price", "Revenue"], start=1):
        Q1  = df[col].quantile(0.25)
        Q3  = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outlier_mask = (df[col] < lower) | (df[col] > upper)

        fig.add_trace(go.Box(
            y=df[col],
            name=col,
            boxpoints="outliers",
            marker_color="#ef4444" if outlier_mask.sum() > 0 else "#22c55e",
            line_color="#374151"
        ), row=1, col=i)

    fig.update_layout(
        title="Box Plots — Outlier Visualization",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

    # Outlier table
    Q1_r  = df["Revenue"].quantile(0.25)
    Q3_r  = df["Revenue"].quantile(0.75)
    IQR_r = Q3_r - Q1_r
    outliers = df[(df["Revenue"] < Q1_r - 1.5 * IQR_r) |
                  (df["Revenue"] > Q3_r + 1.5 * IQR_r)]

    if len(outliers) > 0:
        st.warning(f"⚠️ {len(outliers)} outlier(s) detected in Revenue column:")
        st.dataframe(outliers[["Product_Name", "Category", "Quantity", "Price", "Revenue"]],
                     use_container_width=True)
    else:
        st.success("✅ No Revenue outliers found!")


# ─────────────────────────────────────────────
# 6. Missing Values Heatmap
# ─────────────────────────────────────────────
def plot_missing_values(df: pd.DataFrame):
    st.markdown("### 🕳️ Missing Values Check")

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    miss_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Count": missing.values,
        "Missing %": missing_pct.values
    })

    if missing.sum() == 0:
        st.success("✅ No missing values found — data is complete!")
    else:
        fig = px.bar(
            miss_df[miss_df["Missing Count"] > 0],
            x="Column", y="Missing %",
            title="Missing Values by Column (%)",
            color="Missing %",
            color_continuous_scale="Reds",
            text_auto=True
        )
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(miss_df, use_container_width=True)


# ─────────────────────────────────────────────
# 7. Main EDA Runner
# ─────────────────────────────────────────────
def run_eda(df: pd.DataFrame):
    """
    It runs the EDA pipeline.
    Call this from app.py.
    """
    st.markdown("## 🔬 Phase 2 — Exploratory Data Analysis (EDA)")

    if df.empty:
        st.warning("⚠️ Please upload a CSV file in the Data Ingestion tab first.")
        st.stop()

    if len(df) < 3:
        st.warning("⚠️ EDA requires at least 3 records.")
        st.stop()

    # ── Tabs for each section ──
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Distribution",
        "🔥 Correlation",
        "🏷️ Categories",
        "🏆 Products",
        "⚠️ Outliers",
        "🕳️ Missing Values"
    ])

    with tab1:
        plot_revenue_distribution(df)

    with tab2:
        plot_correlation_heatmap(df)

    with tab3:
        plot_category_analysis(df)

    with tab4:
        plot_product_analysis(df)

    with tab5:
        plot_outliers(df)

    with tab6:
        plot_missing_values(df)