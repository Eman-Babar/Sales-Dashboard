import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

import database as db
import report
import data_loader
import eda
import timeseries
import ml_models
import analytics as adv_analytics

# =====================================================
# PHASE 6 — FINAL POLISHED DASHBOARD
# =====================================================

st.set_page_config(
    page_title="Sales DS Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); }
    [data-testid="stSidebar"] * { color: #e0e7ff !important; }
    [data-testid="stSidebar"] .stRadio label { font-size: 0.95rem; padding: 4px 0; }
    .metric-card {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        border-radius: 12px; padding: 20px; color: white;
        text-align: center; margin-bottom: 10px;
    }
    .metric-card h2 { font-size: 2rem; margin: 0; }
    .metric-card p  { margin: 0; opacity: 0.85; font-size: 0.9rem; }
    div[data-testid="stMetric"] {
        background: #f8fafc; border-radius: 10px;
        padding: 15px; border-left: 4px solid #6366f1;
    }
    .stTabs [data-baseweb="tab"] { font-size: 0.9rem; }
    .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ================= USERS =================
USERS = {
    "admin": {"password": "admin123", "role": "admin"},
    "user" : {"password": "user123",  "role": "employee"}
}

# ================= SESSION STATE =================
for key, val in [("logged_in", False), ("role", None),
                  ("user", None), ("cleaned_df", None)]:
    if key not in st.session_state:
        st.session_state[key] = val


# ================= LOGIN =================
def login():
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("## 🔐 Sales DS Dashboard")
        st.markdown("##### Portfolio Data Science Project")
        st.divider()

        username = st.text_input("👤 Username", placeholder="admin / user")
        password = st.text_input("🔑 Password", type="password", placeholder="••••••••")

        if st.button("Login →", type="primary", use_container_width=True):
            if username in USERS and USERS[username]["password"] == password:
                st.session_state.logged_in = True
                st.session_state.role      = USERS[username]["role"]
                st.session_state.user      = username
                st.rerun()
            else:
                st.error("Invalid credentials")

# ================= LOGOUT =================
def logout():
    st.session_state.logged_in = False
    st.rerun()


# ================= LOAD DATA =================
def load_data() -> pd.DataFrame:
    rows = db.get_sales()
    cols = ["Order_ID","Product_Name","Category","Quantity","Price","Revenue","Date"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


# ================= SIDEBAR =================
def render_sidebar(df):
    with st.sidebar:
        st.markdown("### 📊 DS Dashboard")
        st.divider()

        # User info
        role_badge = "🔴 Admin" if st.session_state.role == "admin" else "🟢 Employee"
        st.markdown(f"**👤 {st.session_state.user}**")
        st.markdown(f"**{role_badge}**")
        st.divider()

        # Data source indicator
        if st.session_state.cleaned_df is not None:
            n = len(st.session_state.cleaned_df)
            st.success(f"📂 CSV loaded — {n} rows")
        else:
            n = len(df)
            st.info(f"🗄️ DB data — {n} rows")

        st.divider()

        # Navigation
        st.markdown("**Navigate**")

        ds_pages = [
            "📂 Data Ingestion",
            "🔬 EDA",
            "📈 Time-Series",
            "🤖 ML Models",
            "🧠 Advanced Analytics",
        ]

        base_pages = ["🏠 Dashboard", "➕ Add Sales", "📋 Sales Data"]
        admin_pages = ["🛠️ Admin Panel"] if st.session_state.role == "admin" else []

        all_pages = base_pages + ds_pages + admin_pages
        page = st.radio("", all_pages, label_visibility="collapsed")

        st.divider()

        # Quick stats in sidebar
        if not df.empty:
            st.markdown("**Quick Stats**")
            st.metric("Total Revenue", f"PKR {df['Revenue'].sum():,.0f}")
            st.metric("Total Orders",  len(df))

        st.divider()

        # Report button
        if st.button("📄 Generate PDF Report", use_container_width=True):
            if not df.empty:
                try:
                    path = report.generate_report(df)
                    st.success(f"✅ Report saved!")
                    st.caption(f"📁 {path}")
                except Exception as e:
                    st.error(f"Report error: {e}")
            else:
                st.warning("No data yet")

        if st.button("🚪 Logout", use_container_width=True):
            logout()

    return page


# ================= DASHBOARD PAGE =================
def render_dashboard(df):
    st.markdown("# 🏠 Dashboard")
    st.caption("Business overview — real-time metrics")

    if df.empty:
        st.info("📂 No data available — please upload a CSV file or add sales data first.")
        return

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # ── KPI Row ──
    total_rev    = df["Revenue"].sum()
    total_orders = len(df)
    avg_order    = df["Revenue"].mean()
    best_product = df.groupby("Product_Name")["Revenue"].sum().idxmax()
    best_cat     = df.groupby("Category")["Revenue"].sum().idxmax()
    unique_prods = df["Product_Name"].nunique()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("💰 Total Revenue",   f"PKR {total_rev:,.0f}")
    c2.metric("📦 Total Orders",    total_orders)
    c3.metric("📊 Avg Order Value", f"PKR {avg_order:,.0f}")
    c4.metric("🏆 Best Product",    best_product)
    c5.metric("🏷️ Best Category",  best_cat)
    c6.metric("🛍️ Products",       unique_prods)

    st.divider()

    # ── Charts ──
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            df.groupby("Product_Name")["Revenue"].sum().reset_index()
              .sort_values("Revenue", ascending=False),
            x="Product_Name", y="Revenue",
            title="Revenue by Product",
            color="Revenue", color_continuous_scale="Viridis",
            text_auto=True
        )
        fig.update_layout(height=360, xaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.pie(
            df, names="Category", values="Revenue",
            title="Revenue Share by Category",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig2.update_traces(textposition="inside", textinfo="percent+label")
        fig2.update_layout(height=360)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Revenue over time ──
    daily = df.groupby("Date")["Revenue"].sum().reset_index()
    fig3  = px.area(
        daily, x="Date", y="Revenue",
        title="Revenue Over Time",
        color_discrete_sequence=["#6366f1"]
    )
    fig3.update_layout(height=300)
    st.plotly_chart(fig3, use_container_width=True)

    # ── Recent orders ──
    st.markdown("#### 🕐 Recent Orders")
    st.dataframe(
        df.sort_values("Date", ascending=False).head(10)
          .reset_index(drop=True),
        use_container_width=True
    )


# ================= ADD SALES PAGE =================
def render_add_sales():
    st.markdown("# ➕ Add New Sale")

    col1, col2 = st.columns([1.5, 1])

    with col1:
        with st.form("add_sale_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                product  = st.text_input("Product Name")
                category = st.selectbox("Category",
                                        ["Electronics","Accessories","Clothing","Other"])
            with c2:
                quantity = st.number_input("Quantity", min_value=1, value=1)
                price    = st.number_input("Price (PKR)", min_value=1, value=1000)

            date    = st.date_input("Date")
            revenue = quantity * price
            st.info(f"💰 Revenue = {quantity} × PKR {price:,} = **PKR {revenue:,}**")

            submitted = st.form_submit_button("✅ Add Sale", type="primary", use_container_width=True)

        if submitted:
            if not product.strip():
                st.error("Product name required!")
            else:
                db.add_sale(product, category, quantity, price, date)
                st.success(f"✅ Sale added — PKR {revenue:,} revenue recorded!")
                st.balloons()

    with col2:
        st.markdown("#### 📋 Tips")
        st.markdown("""
        - Keep the product name unique
        - Revenue will be calculated automatically
        - After adding data, use the Data Ingestion tab for CSV uploads
        - View analysis in the EDA tab
        """)


# ================= SALES DATA PAGE =================
def render_sales_data(df):
    st.markdown("# 📋 Sales Records")

    if df.empty:
        st.info("No records available yet.")
        return

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        cats = ["All"] + df["Category"].unique().tolist()
        sel_cat = st.selectbox("Category Filter", cats)
    with col2:
        prods = ["All"] + df["Product_Name"].unique().tolist()
        sel_prod = st.selectbox("Product Filter", prods)
    with col3:
        sort_by = st.selectbox("Sort By", ["Date","Revenue","Quantity","Price"])

    filtered = df.copy()
    if sel_cat  != "All": filtered = filtered[filtered["Category"]    == sel_cat]
    if sel_prod != "All": filtered = filtered[filtered["Product_Name"]== sel_prod]
    filtered = filtered.sort_values(sort_by, ascending=False).reset_index(drop=True)

    st.markdown(f"**{len(filtered)} records** found")
    st.dataframe(filtered, use_container_width=True)

    # Download
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Filtered CSV", csv,
                       "filtered_sales.csv", "text/csv")


# ================= ADMIN PAGE =================
def render_admin(df):
    st.markdown("# 🛠️ Admin Panel")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("💰 Total Revenue",  f"PKR {df['Revenue'].sum():,.0f}")
    col2.metric("📦 Total Orders",   len(df))
    col3.metric("🛍️ Products",      df["Product_Name"].nunique())
    col4.metric("🏷️ Categories",    df["Category"].nunique())

    st.divider()

    st.markdown("#### 📊 Category Breakdown")
    cat_summary = df.groupby("Category").agg(
        Orders  = ("Order_ID",  "count"),
        Revenue = ("Revenue",   "sum"),
        Avg_Rev = ("Revenue",   "mean"),
    ).round(2).reset_index()
    st.dataframe(cat_summary, use_container_width=True)

    st.markdown("#### 🏆 Top 10 Products")
    top_prods = df.groupby("Product_Name")["Revenue"].sum()\
                  .sort_values(ascending=False).head(10).reset_index()
    fig = px.bar(top_prods, x="Revenue", y="Product_Name",
                 orientation="h", color="Revenue",
                 color_continuous_scale="Viridis")
    fig.update_layout(height=380, yaxis={"categoryorder":"total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 📋 Full Data")
    st.dataframe(df, use_container_width=True)


# =====================================================
# MAIN APP
# =====================================================
if not st.session_state.logged_in:
    login()

else:
    df   = load_data()
    page = render_sidebar(df)

    # Strip emoji prefix for matching
    page_clean = page.split(" ", 1)[-1].strip()

    active_df = (st.session_state.cleaned_df
                 if st.session_state.cleaned_df is not None
                 else df)

    if   page_clean == "Dashboard":
        render_dashboard(df)

    elif page_clean == "Add Sales":
        render_add_sales()

    elif page_clean == "Sales Data":
        render_sales_data(df)

    elif page_clean == "Data Ingestion":
        cleaned = data_loader.run_data_pipeline()
        if cleaned is not None and not cleaned.empty:
            st.session_state.cleaned_df = cleaned
            st.success("✅ Cleaned data saved — used in other tabs")
            st.divider()
            st.markdown("### 💾 Save in Database")
            st.info(f"Yeh {len(cleaned)} Rows can be bulk inserted into the database.")
            if st.button("⬆️ Save to Database", type="primary"):
                try:
                    inserted, skipped = db.bulk_insert(cleaned)
                    st.success(f"✅ {inserted} rows inserted, {skipped} skipped!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Insert error: {e}")

    elif page_clean == "EDA":
        eda.run_eda(active_df)

    elif page_clean == "Time-Series":
        timeseries.run_timeseries(active_df)

    elif page_clean == "ML Models":
        ml_models.run_ml(active_df)

    elif page_clean == "Advanced Analytics":
        adv_analytics.run_analytics(active_df)

    elif page_clean == "Admin Panel":
        if st.session_state.role == "admin":
            render_admin(df)
        else:
            st.error("🚫 Admin access only!")