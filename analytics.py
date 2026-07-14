import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# =====================================================
# PHASE 5 — ADVANCED ANALYTICS
# =====================================================


# ─────────────────────────────────────────────
# 1. Product Segmentation — K-Means Clustering
# ─────────────────────────────────────────────
def run_product_clustering(df):
    st.markdown("### 🔵 Product Segmentation (K-Means Clustering)")

    prod_df = df.groupby("Product_Name").agg(
        Total_Revenue = ("Revenue",  "sum"),
        Total_Qty     = ("Quantity", "sum"),
        Avg_Price     = ("Price",    "mean"),
        Order_Count   = ("Order_ID", "count"),
    ).reset_index()

    if len(prod_df) < 3:
        st.info("ℹ️ For Clustering minimum 3 products are required")
        return prod_df

    features = ["Total_Revenue", "Total_Qty", "Avg_Price", "Order_Count"]
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(prod_df[features])

    max_k      = min(6, len(prod_df) - 1)
    inertias   = []
    sil_scores = []
    k_range    = range(2, max_k + 1)

    for k in k_range:
        km  = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, lbl))

    best_k = list(k_range)[int(np.argmax(sil_scores))]

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    prod_df["Cluster"] = km_final.fit_predict(X_scaled).astype(str)

    cluster_stats   = prod_df.groupby("Cluster")["Total_Revenue"].mean()
    sorted_clusters = cluster_stats.sort_values(ascending=False).index.tolist()
    tier_names = ["🥇 High Value", "🥈 Mid Value", "🥉 Low Value",
                  "📦 Budget", "⭐ Premium", "🔵 Standard"]
    label_map = {c: tier_names[i] if i < len(tier_names) else f"Cluster {i+1}"
                 for i, c in enumerate(sorted_clusters)}
    prod_df["Segment"] = prod_df["Cluster"].map(label_map)

    col1, col2 = st.columns(2)
    with col1:
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(
            x=list(k_range), y=inertias, mode="lines+markers",
            line=dict(color="#6366f1", width=2), marker=dict(size=8)
        ))
        fig_elbow.update_layout(title="Elbow Method — Optimal K",
                                 xaxis_title="K", yaxis_title="Inertia", height=320)
        st.plotly_chart(fig_elbow, use_container_width=True)

    with col2:
        fig_sil = go.Figure()
        fig_sil.add_trace(go.Bar(
            x=list(k_range), y=sil_scores,
            marker_color=["#22c55e" if s == max(sil_scores) else "#6366f1" for s in sil_scores],
            text=[f"{s:.3f}" for s in sil_scores], textposition="outside"
        ))
        fig_sil.add_annotation(x=best_k, y=max(sil_scores),
                                text=f"✅ Best K={best_k}", showarrow=True, arrowhead=2,
                                font=dict(color="#22c55e", size=13))
        fig_sil.update_layout(title="Silhouette Score per K",
                               xaxis_title="K", yaxis_title="Silhouette Score", height=320)
        st.plotly_chart(fig_sil, use_container_width=True)

    st.info(f"✅ Optimal clusters: **K = {best_k}** (highest silhouette score)")

    fig_scatter = px.scatter(
        prod_df, x="Total_Qty", y="Total_Revenue",
        color="Segment", size="Avg_Price",
        hover_name="Product_Name", text="Product_Name",
        title="Product Clusters — Revenue vs Quantity (bubble = Avg Price)",
        size_max=50, color_discrete_sequence=px.colors.qualitative.Set1
    )
    fig_scatter.update_traces(textposition="top center")
    fig_scatter.update_layout(height=450)
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("#### 📋 Segment Summary")
    seg_summary = prod_df.groupby("Segment").agg(
        Products    = ("Product_Name",  "count"),
        Avg_Revenue = ("Total_Revenue", "mean"),
        Avg_Qty     = ("Total_Qty",     "mean"),
        Avg_Price   = ("Avg_Price",     "mean"),
    ).round(2).reset_index()
    st.dataframe(seg_summary, use_container_width=True)

    with st.expander("📦 Full Product-Segment Table"):
        st.dataframe(prod_df[["Product_Name","Segment","Total_Revenue",
                               "Total_Qty","Avg_Price","Order_Count"]],
                     use_container_width=True)
    return prod_df


# ─────────────────────────────────────────────
# 2. Category Performance Matrix
# ─────────────────────────────────────────────
def plot_category_performance(df):
    st.markdown("### 📊 Category Performance Matrix")

    cat_df = df.groupby("Category").agg(
        Total_Revenue   = ("Revenue",      "sum"),
        Total_Orders    = ("Order_ID",     "count"),
        Avg_Price       = ("Price",        "mean"),
        Total_Qty       = ("Quantity",     "sum"),
        Unique_Products = ("Product_Name", "nunique"),
    ).reset_index().round(2)

    cat_df["Revenue_per_Order"] = (cat_df["Total_Revenue"] / cat_df["Total_Orders"]).round(2)
    cat_df["Revenue_Share_%"]   = (cat_df["Total_Revenue"] / cat_df["Total_Revenue"].sum() * 100).round(1)

    fig = px.scatter(
        cat_df, x="Total_Orders", y="Total_Revenue",
        size="Total_Qty", color="Category", text="Category",
        title="Category Matrix — Orders vs Revenue (bubble = Quantity)",
        hover_data=["Avg_Price", "Revenue_per_Order", "Revenue_Share_%"],
        size_max=80, color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(len(cat_df))
    for i, (_, row) in enumerate(cat_df.iterrows()):
        with cols[i]:
            st.metric(label=row["Category"],
                      value=f"PKR {row['Total_Revenue']:,.0f}",
                      delta=f"{row['Revenue_Share_%']}% share")

    st.dataframe(cat_df, use_container_width=True)


# ─────────────────────────────────────────────
# 3. Pareto Analysis
# ─────────────────────────────────────────────
def plot_pareto(df):
    st.markdown("### 📐 Pareto Analysis — 80/20 Rule")

    prod_rev = df.groupby("Product_Name")["Revenue"].sum().sort_values(ascending=False).reset_index()
    prod_rev.columns = ["Product", "Revenue"]
    prod_rev["Cumulative_%"]    = (prod_rev["Revenue"].cumsum() / prod_rev["Revenue"].sum() * 100).round(1)
    prod_rev["Revenue_Share_%"] = (prod_rev["Revenue"] / prod_rev["Revenue"].sum() * 100).round(1)

    top80        = prod_rev[prod_rev["Cumulative_%"] <= 80]
    pct_products = round(len(top80) / len(prod_rev) * 100, 1)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=prod_rev["Product"], y=prod_rev["Revenue"], name="Revenue",
        marker_color="#6366f1",
        text=prod_rev["Revenue_Share_%"].astype(str) + "%",
        textposition="outside"
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=prod_rev["Product"], y=prod_rev["Cumulative_%"],
        name="Cumulative %", line=dict(color="#f59e0b", width=3),
        mode="lines+markers", marker=dict(size=8)
    ), secondary_y=True)
    fig.add_hline(y=80, line_dash="dash", line_color="#ef4444",
                  annotation_text="80% Revenue Line", secondary_y=True)
    fig.update_layout(title="Pareto Chart — Product Revenue Contribution",
                      xaxis_title="Product", height=420)
    fig.update_yaxes(title_text="Revenue (PKR)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", secondary_y=True, range=[0, 115])
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("🏆 Top Products (80% rev)", f"{len(top80)} / {len(prod_rev)}")
    col2.metric("📊 They represent",          f"{pct_products}% of products")
    col3.metric("💰 Top product share",
                f"{prod_rev.iloc[0]['Revenue_Share_%']}%", prod_rev.iloc[0]["Product"])


# ─────────────────────────────────────────────
# 4. Revenue Heatmap
# ─────────────────────────────────────────────
def plot_revenue_heatmap(df):
    st.markdown("### 🗓️ Revenue Heatmap — Day of Week x Month")

    df = df.copy()
    df["Date"]       = pd.to_datetime(df["Date"])
    df["DayOfWeek"]  = df["Date"].dt.day_name()
    df["Month_Year"] = df["Date"].dt.strftime("%b %Y")

    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

    pivot = df.groupby(["DayOfWeek","Month_Year"])["Revenue"].sum().unstack(fill_value=0)
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])

    if pivot.empty or pivot.shape[1] < 1:
        st.info("ℹ️ Multiple dates data is required for the heatmap.")
        return

    fig = px.imshow(pivot, title="Revenue Heatmap",
                    color_continuous_scale="Viridis", aspect="auto", text_auto=True)
    fig.update_layout(height=380, xaxis_title="Month", yaxis_title="Day of Week")
    st.plotly_chart(fig, use_container_width=True)

    day_totals = df.groupby("DayOfWeek")["Revenue"].sum().reindex(
        [d for d in day_order if d in df["DayOfWeek"].unique()])
    if not day_totals.empty:
        col1, col2 = st.columns(2)
        col1.metric("📈 Best Day",  day_totals.idxmax(), f"PKR {day_totals.max():,.0f}")
        col2.metric("📉 Worst Day", day_totals.idxmin(), f"PKR {day_totals.min():,.0f}")


# ─────────────────────────────────────────────
# 5. Price Sensitivity
# ─────────────────────────────────────────────
def plot_price_sensitivity(df):
    st.markdown("### 💲 Price Sensitivity Analysis")

    if len(df) < 4:
        st.info("ℹ️ More data is needed for price sensitivity analysis.")
        return

    df = df.copy()
    n_bins = min(5, df["Price"].nunique())
    if n_bins < 2:
        st.info("ℹ️ Multiple price points are not available.")
        return

    labels = [f"Tier {i+1}" for i in range(n_bins)]
    try:
        df["Price_Bin"] = pd.qcut(df["Price"], q=n_bins, duplicates="drop", labels=False)
        df["Price_Bin"] = df["Price_Bin"].apply(lambda x: labels[int(x)] if pd.notna(x) else None)
    except Exception:
        st.info("ℹ️ Price bins could not be created — more diverse pricing data is required")
        return

    bin_df = df.groupby("Price_Bin").agg(
        Avg_Qty     = ("Quantity", "mean"),
        Avg_Revenue = ("Revenue",  "mean"),
        Order_Count = ("Order_ID", "count"),
        Avg_Price   = ("Price",    "mean"),
    ).reset_index().round(2)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(bin_df, x="Price_Bin", y="Avg_Qty",
                     title="Avg Quantity per Price Tier",
                     color="Avg_Qty", color_continuous_scale="Blues", text_auto=True)
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.bar(bin_df, x="Price_Bin", y="Avg_Revenue",
                      title="Avg Revenue per Price Tier",
                      color="Avg_Revenue", color_continuous_scale="Greens", text_auto=True)
        fig2.update_layout(height=340)
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.scatter(df, x="Price", y="Quantity", color="Category",
                      trendline="ols", title="Price vs Quantity — Trend per Category",
                      hover_name="Product_Name",
                      color_discrete_sequence=px.colors.qualitative.Set2)
    fig3.update_layout(height=400)
    st.plotly_chart(fig3, use_container_width=True)

    corr_val  = df["Price"].corr(df["Quantity"])
    direction = ("inverse — if price increase then qty decreses"
                 if corr_val < 0 else
                 "positive — if price increase then qty also increases")
    st.metric("📊 Price–Quantity Correlation", f"{corr_val:.3f}",
              delta=direction,
              delta_color="inverse" if corr_val < -0.3 else "normal")


# ─────────────────────────────────────────────
# 6. Main Runner
# ─────────────────────────────────────────────
def run_analytics(df):
    st.markdown("## 🧠 Phase 5 — Advanced Analytics")

    if df.empty:
        st.warning("⚠️ First, upload a CSV file in the Data Ingestion tab.")
        st.stop()

    if len(df) < 3:
        st.warning("⚠️ At least 3 records are required for analytics.")
        st.stop()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔵 Product Clustering",
        "📊 Category Matrix",
        "📐 Pareto 80/20",
        "🗓️ Revenue Heatmap",
        "💲 Price Sensitivity",
    ])

    with tab1:
        run_product_clustering(df)
    with tab2:
        plot_category_performance(df)
    with tab3:
        plot_pareto(df)
    with tab4:
        plot_revenue_heatmap(df)
    with tab5:
        plot_price_sensitivity(df)