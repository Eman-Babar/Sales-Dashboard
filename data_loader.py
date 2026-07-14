import pandas as pd
import numpy as np
import streamlit as st
import io

# =====================================================
# PHASE 1 — DATA INGESTION + CLEANING
# =====================================================

REQUIRED_COLUMNS = ["Product_Name", "Category", "Quantity", "Price", "Revenue", "Date"]

VALID_CATEGORIES = ["Electronics", "Accessories", "Clothing", "Other"]

# ─────────────────────────────────────────────
# 1. CSV Upload
# ─────────────────────────────────────────────
def upload_csv():
    """
    Streamlit file uploader for CSV.
    Returns raw uploaded file or None.
    """
    uploaded = st.file_uploader(
        "📂 CSV file upload karein",
        type=["csv"],
        help="These columns must be present: Product_Name, Category, Quantity, Price, Revenue, Date"
    )
    return uploaded


# ─────────────────────────────────────────────
# 2. Load + Validate
# ─────────────────────────────────────────────
def load_csv(file) -> pd.DataFrame:
    """
    It loads the CSV file into a DataFrame.
    It detects missing columns and returns an error if any required columns are not found.
    """
    try:
        df = pd.read_csv(file)
    except Exception as e:
        st.error(f"❌ Error in file reading: {e}")
        return pd.DataFrame()

    # Column name strip (spaces remove karo)
    df.columns = df.columns.str.strip()

    # Required columns check
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        st.error(f"❌ The following columns are missing: {missing}")
        st.info("ℹ️ The CSV file must contain these columns: " + ", ".join(REQUIRED_COLUMNS))
        return pd.DataFrame()

    return df


# ─────────────────────────────────────────────
# 3. Data Cleaning Pipeline
# ─────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Complete cleaning pipeline.
    Returns (cleaned_df, report) where all cleaning details are present in report
    """
    report = {}
    original_rows = len(df)

    df = df.copy()

    # ── Step 1: Date column fix ──
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    bad_dates = df["Date"].isna().sum()
    report["bad_dates_removed"] = int(bad_dates)
    df = df.dropna(subset=["Date"])

    # ── Step 2: Numeric columns fix ──
    for col in ["Quantity", "Price", "Revenue"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    numeric_nulls = df[["Quantity", "Price", "Revenue"]].isna().sum().sum()
    report["numeric_nulls_removed"] = int(numeric_nulls)
    df = df.dropna(subset=["Quantity", "Price", "Revenue"])

    # ── Step 3: Negative values remove ──
    neg_mask = (df["Quantity"] < 0) | (df["Price"] < 0) | (df["Revenue"] < 0)
    report["negative_values_removed"] = int(neg_mask.sum())
    df = df[~neg_mask]

    # ── Step 4: Duplicate rows remove ──
    dupes = df.duplicated().sum()
    report["duplicates_removed"] = int(dupes)
    df = df.drop_duplicates()

    # ── Step 5: String columns clean ──
    df["Product_Name"] = df["Product_Name"].astype(str).str.strip().str.title()
    df["Category"]     = df["Category"].astype(str).str.strip().str.title()

    # ── Step 6: Revenue recalculate (consistency check) ──
    calculated_revenue = df["Quantity"] * df["Price"]
    mismatch = (df["Revenue"] - calculated_revenue).abs() > 1
    if mismatch.sum() > 0:
        report["revenue_recalculated"] = int(mismatch.sum())
        df.loc[mismatch, "Revenue"] = calculated_revenue[mismatch]
    else:
        report["revenue_recalculated"] = 0

    # ── Step 7: Outlier detection (IQR method) ──
    Q1 = df["Revenue"].quantile(0.25)
    Q3 = df["Revenue"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 3 * IQR
    upper = Q3 + 3 * IQR
    outliers = df[(df["Revenue"] < lower) | (df["Revenue"] > upper)]
    report["outliers_detected"] = int(len(outliers))
    report["outlier_products"] = outliers["Product_Name"].tolist() if len(outliers) > 0 else []

    # ── Step 8: Sort by date ──
    df = df.sort_values("Date").reset_index(drop=True)

    # ── Step 9: Order_ID reassign ──
    df["Order_ID"] = range(1001, 1001 + len(df))

    report["original_rows"] = original_rows
    report["final_rows"]    = len(df)
    report["rows_removed"]  = original_rows - len(df)

    return df, report


# ─────────────────────────────────────────────
# 4. Cleaning Report Display
# ─────────────────────────────────────────────
def show_cleaning_report(report: dict):
    """
    Summary shows in streamlit after cleaning phase
    """
    st.markdown("### Data Cleaning Report")

    col1, col2, col3 = st.columns(3)
    col1.metric("📥 Original Rows",  report.get("original_rows", 0))
    col2.metric("✅ Final Rows",     report.get("final_rows", 0))
    col3.metric("🗑️ Rows Removed",  report.get("rows_removed", 0),
                delta=f"-{report.get('rows_removed', 0)}", delta_color="inverse")

    st.markdown("---")

    details = {
        "❌ Bad dates removed"       : report.get("bad_dates_removed", 0),
        "🔢 Numeric nulls removed"   : report.get("numeric_nulls_removed", 0),
        "➖ Negative values removed" : report.get("negative_values_removed", 0),
        "🔁 Duplicates removed"      : report.get("duplicates_removed", 0),
        "💰 Revenue recalculated"    : report.get("revenue_recalculated", 0),
        "📊 Outliers detected"       : report.get("outliers_detected", 0),
    }

    for label, value in details.items():
        color = "🟡" if value > 0 else "🟢"
        st.write(f"{color} **{label}:** {value}")

    if report.get("outlier_products"):
        st.warning(f"⚠️ Outlier products: {', '.join(report['outlier_products'])}")
        st.caption("These rows have not been removed — they are only flagged.")

    if report.get("rows_removed", 0) == 0:
        st.success("✅ Data is absolutely clean — no row has been removed")
    else:
        st.info(f"ℹ️ {report['rows_removed']} rows removed after cleaning")


# ─────────────────────────────────────────────
# 5. Data Summary Stats
# ─────────────────────────────────────────────
def get_data_summary(df: pd.DataFrame) -> dict:
    """
    It returns a basic dataset summary.
    """
    if df.empty:
        return {}

    return {
        "total_rows"       : len(df),
        "total_columns"    : len(df.columns),
        "date_range_start" : df["Date"].min().strftime("%Y-%m-%d"),
        "date_range_end"   : df["Date"].max().strftime("%Y-%m-%d"),
        "total_revenue"    : df["Revenue"].sum(),
        "avg_revenue"      : df["Revenue"].mean(),
        "total_orders"     : len(df),
        "unique_products"  : df["Product_Name"].nunique(),
        "unique_categories": df["Category"].nunique(),
        "categories"       : df["Category"].unique().tolist(),
        "missing_values"   : df.isnull().sum().to_dict(),
        "dtypes"           : df.dtypes.astype(str).to_dict(),
    }


def show_data_summary(df: pd.DataFrame):
    """
    It shows a quick overview of the dataset in Streamlit.
    """
    summary = get_data_summary(df)
    if not summary:
        return

    st.markdown("### 📋 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📦 Total Orders",    summary["total_rows"])
    col2.metric("🏷️ Products",        summary["unique_products"])
    col3.metric("📁 Categories",      summary["unique_categories"])
    col4.metric("💰 Total Revenue",   f"PKR {summary['total_revenue']:,.0f}")

    st.markdown(f"📅 **Date Range:** {summary['date_range_start']} → {summary['date_range_end']}")
    st.markdown(f"📊 **Categories:** {', '.join(summary['categories'])}")

    with st.expander("🔍 Column Details (dtypes + missing values)"):
        dtype_df = pd.DataFrame({
            "Column"        : list(summary["dtypes"].keys()),
            "Type"          : list(summary["dtypes"].values()),
            "Missing Values": [summary["missing_values"].get(c, 0) for c in summary["dtypes"].keys()]
        })
        st.dataframe(dtype_df, use_container_width=True)


# ─────────────────────────────────────────────
# 6. Main Pipeline Function
# ─────────────────────────────────────────────
def run_data_pipeline() -> pd.DataFrame:
    """
    Phase 1 pipeline:
    Upload → Load → Clean → Summary
    Returns cleaned DataFrame.
    Call this from app.py.
    """
    st.markdown("## 📂 Phase 1 — Data Ingestion & Cleaning")

    uploaded = upload_csv()

    if uploaded is None:
        st.info("👆 Please upload a CSV file to proceed.")
        return pd.DataFrame()

    st.success(f"✅ File received: **{uploaded.name}**")

    # Load
    df_raw = load_csv(uploaded)
    if df_raw.empty:
        return pd.DataFrame()

    st.markdown(f"📥 **Raw data:** {len(df_raw)} rows loaded")

    # Clean
    with st.spinner("Data is cleaning ..."):
        df_clean, report = clean_data(df_raw)

    # Report
    show_cleaning_report(report)

    st.markdown("---")

    # Summary
    show_data_summary(df_clean)

    # Raw data preview
    with st.expander("👀 Raw Data Preview"):
        st.dataframe(df_raw.head(20), use_container_width=True)

    # Clean data preview
    with st.expander("✅ Cleaned Data Preview"):
        st.dataframe(df_clean.head(20), use_container_width=True)

    # Download cleaned CSV
    csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Cleaned CSV ",
        data=csv_bytes,
        file_name="cleaned_sales_data.csv",
        mime="text/csv"
    )

    return df_clean