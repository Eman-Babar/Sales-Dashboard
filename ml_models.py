import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# =====================================================
# PHASE 4 — MACHINE LEARNING MODELS
# =====================================================


# ─────────────────────────────────────────────
# 1. Feature Engineering
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    It generates ML features from raw sales data.
    Returns (feature_df, feature_names)
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # ── Date-based features ──
    df["Day_Index"]   = (df["Date"] - df["Date"].min()).dt.days
    df["Day_of_Week"] = df["Date"].dt.dayofweek          # 0=Mon, 6=Sun
    df["Month"]       = df["Date"].dt.month
    df["Day_of_Month"]= df["Date"].dt.day
    df["Is_Weekend"]  = (df["Day_of_Week"] >= 5).astype(int)

    # ── Lag features (agar enough rows hain) ──
    if len(df) >= 3:
        df["Revenue_Lag1"] = df["Revenue"].shift(1).fillna(df["Revenue"].mean())
        df["Revenue_Lag2"] = df["Revenue"].shift(2).fillna(df["Revenue"].mean())
    else:
        df["Revenue_Lag1"] = df["Revenue"].mean()
        df["Revenue_Lag2"] = df["Revenue"].mean()

    # ── Rolling stats ──
    df["Revenue_RollMean3"] = df["Revenue"].rolling(window=min(3, len(df)),
                                                     min_periods=1).mean()

    # ── Category encoding ──
    le = LabelEncoder()
    df["Category_Enc"] = le.fit_transform(df["Category"].astype(str))

    feature_cols = [
        "Day_Index", "Day_of_Week", "Month", "Day_of_Month",
        "Is_Weekend", "Quantity", "Price",
        "Revenue_Lag1", "Revenue_Lag2", "Revenue_RollMean3",
        "Category_Enc"
    ]

    return df, feature_cols


# ─────────────────────────────────────────────
# 2. Build & Evaluate All Models
# ─────────────────────────────────────────────
def train_all_models(df: pd.DataFrame, feature_cols: list) -> dict:
    """
    Train Multiple ML models and compare them.
    Returns dict with model results.
    """
    X = df[feature_cols]
    y = df["Revenue"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {
        "Linear Regression" : LinearRegression(),
        "Ridge Regression"  : Ridge(alpha=1.0),
        "Lasso Regression"  : Lasso(alpha=1.0, max_iter=5000),
        "Random Forest"     : RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting" : GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42,
                                          verbosity=0, eval_metric="rmse")

    results = {}
    cv_folds = min(5, len(df))

    for name, model in models.items():
        try:
            use_X = X_scaled if name in ["Linear Regression", "Ridge Regression",
                                          "Lasso Regression"] else X

            # Cross-validation
            cv_scores = cross_val_score(
                model, use_X, y,
                cv=cv_folds,
                scoring="r2"
            )

            # Train/test split
            if len(df) >= 4:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    use_X, y, test_size=0.2, random_state=42
                )
                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_te)
            else:
                model.fit(use_X, y)
                y_pred = model.predict(use_X)
                y_te   = y

            mse  = mean_squared_error(y_te, y_pred)
            mae  = mean_absolute_error(y_te, y_pred)
            rmse = np.sqrt(mse)
            r2   = r2_score(y_te, y_pred)

            results[name] = {
                "model"    : model,
                "cv_mean"  : cv_scores.mean(),
                "cv_std"   : cv_scores.std(),
                "rmse"     : rmse,
                "mae"      : mae,
                "r2"       : r2,
                "y_pred"   : y_pred,
                "y_true"   : y_te.values if hasattr(y_te, "values") else y_te,
                "scaler"   : scaler if name in ["Linear Regression",
                                                 "Ridge Regression",
                                                 "Lasso Regression"] else None,
                "use_scaled": name in ["Linear Regression",
                                        "Ridge Regression", "Lasso Regression"]
            }

        except Exception as e:
            st.warning(f"⚠️ {name} Model has not been trained yet : {e}")

    return results


# ─────────────────────────────────────────────
# 3. Model Comparison Chart
# ─────────────────────────────────────────────
def plot_model_comparison(results: dict):
    st.markdown("### 🏆 Model Comparison")

    rows = []
    for name, r in results.items():
        rows.append({
            "Model"   : name,
            "R² Score": round(r["r2"], 4),
            "RMSE"    : round(r["rmse"], 2),
            "MAE"     : round(r["mae"], 2),
            "CV Mean R²": round(r["cv_mean"], 4),
            "CV Std"  : round(r["cv_std"], 4),
        })

    comp_df = pd.DataFrame(rows).sort_values("R² Score", ascending=False)

    # Best model highlight
    best = comp_df.iloc[0]["Model"]
    st.success(f"🥇 Best Model: **{best}** (R² = {comp_df.iloc[0]['R² Score']})")

    # Bar chart — R2
    fig = px.bar(
        comp_df, x="Model", y="R² Score",
        color="R² Score",
        color_continuous_scale="Viridis",
        title="Model Comparison — R² Score (higher = better)",
        text="R² Score"
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(height=380, yaxis_range=[0, 1.1])
    st.plotly_chart(fig, use_container_width=True)

    # RMSE comparison
    col1, col2 = st.columns(2)
    with col1:
        fig2 = px.bar(
            comp_df, x="Model", y="RMSE",
            color="RMSE",
            color_continuous_scale="Reds_r",
            title="RMSE (lower = better)",
            text="RMSE"
        )
        fig2.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig2.update_layout(height=340)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        fig3 = px.bar(
            comp_df, x="Model", y="CV Mean R²",
            error_y=comp_df["CV Std"],
            color="CV Mean R²",
            color_continuous_scale="Greens",
            title="Cross-Validation R² (with std error)",
            text="CV Mean R²"
        )
        fig3.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig3.update_layout(height=340)
        st.plotly_chart(fig3, use_container_width=True)

    # Full table
    st.markdown("#### 📋 Full Metrics Table")
    st.dataframe(comp_df.reset_index(drop=True), use_container_width=True)

    return best, comp_df


# ─────────────────────────────────────────────
# 4. Actual vs Predicted Plot
# ─────────────────────────────────────────────
def plot_actual_vs_predicted(results: dict, selected_model: str):
    st.markdown(f"### 🎯 Actual vs Predicted — {selected_model}")

    r      = results[selected_model]
    y_true = r["y_true"]
    y_pred = r["y_pred"]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=list(range(len(y_true))),
        y=y_true,
        mode="lines+markers",
        name="Actual",
        line=dict(color="#6366f1", width=2),
        marker=dict(size=8)
    ))

    fig.add_trace(go.Scatter(
        x=list(range(len(y_pred))),
        y=y_pred,
        mode="lines+markers",
        name="Predicted",
        line=dict(color="#f59e0b", width=2, dash="dash"),
        marker=dict(size=8, symbol="diamond")
    ))

    fig.update_layout(
        title=f"Actual vs Predicted Revenue ({selected_model})",
        xaxis_title="Sample Index",
        yaxis_title="Revenue (PKR)",
        height=400, hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Residual plot
    residuals = np.array(y_true) - np.array(y_pred)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=list(range(len(residuals))),
        y=residuals,
        marker_color=["#22c55e" if r >= 0 else "#ef4444" for r in residuals],
        name="Residuals"
    ))
    fig2.add_hline(y=0, line_dash="dash", line_color="gray")
    fig2.update_layout(
        title="Residuals (Actual - Predicted)",
        xaxis_title="Sample", yaxis_title="Residual",
        height=320
    )
    st.plotly_chart(fig2, use_container_width=True)


# ─────────────────────────────────────────────
# 5. Feature Importance
# ─────────────────────────────────────────────
def plot_feature_importance(results: dict, feature_cols: list, selected_model: str):
    st.markdown(f"### 📊 Feature Importance — {selected_model}")

    model = results[selected_model]["model"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        st.info("ℹ️ Feature importance for this model isn't available.")
        return

    imp_df = pd.DataFrame({
        "Feature"   : feature_cols,
        "Importance": importances
    }).sort_values("Importance", ascending=True)

    fig = px.bar(
        imp_df, x="Importance", y="Feature",
        orientation="h",
        title=f"Feature Importance ({selected_model})",
        color="Importance",
        color_continuous_scale="Blues",
        text=imp_df["Importance"].round(4)
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    top_feature = imp_df.iloc[-1]["Feature"]
    st.info(f"🔑 Most important feature: **{top_feature}**")


# ─────────────────────────────────────────────
# 6. Revenue Predictor (Interactive)
# ─────────────────────────────────────────────
def revenue_predictor(results: dict, df: pd.DataFrame,
                      feature_cols: list, selected_model: str):
    st.markdown("### 🧮 Revenue Predictor (Real-time)")
    st.caption("Enter values — model predict them!")

    col1, col2, col3 = st.columns(3)

    with col1:
        qty      = st.number_input("Quantity",       min_value=1,    value=5,      step=1)
        price    = st.number_input("Price (PKR)",    min_value=100,  value=5000,   step=100)

    with col2:
        dow      = st.selectbox("Day of Week",
                                ["Monday","Tuesday","Wednesday",
                                 "Thursday","Friday","Saturday","Sunday"])
        month    = st.selectbox("Month", list(range(1, 13)),
                                format_func=lambda x: pd.Timestamp(2026, x, 1).strftime("%B"))

    with col3:
        category = st.selectbox("Category",
                                df["Category"].unique().tolist())
        day_of_month = st.slider("Day of Month", 1, 28, 15)

    dow_map    = {"Monday":0,"Tuesday":1,"Wednesday":2,
                  "Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
    cat_vals   = {c: i for i, c in enumerate(sorted(df["Category"].unique()))}
    is_weekend = 1 if dow_map[dow] >= 5 else 0

    avg_revenue = df["Revenue"].mean()

    input_data = {
        "Day_Index"        : [(df["Date"].max() - df["Date"].min()).days + 1
                               if not df.empty else 30],
        "Day_of_Week"      : [dow_map[dow]],
        "Month"            : [month],
        "Day_of_Month"     : [day_of_month],
        "Is_Weekend"       : [is_weekend],
        "Quantity"         : [qty],
        "Price"            : [price],
        "Revenue_Lag1"     : [avg_revenue],
        "Revenue_Lag2"     : [avg_revenue],
        "Revenue_RollMean3": [avg_revenue],
        "Category_Enc"     : [cat_vals.get(category, 0)],
    }

    input_df = pd.DataFrame(input_data)[feature_cols]

    if st.button("🔮 Predict Revenue", type="primary"):
        try:
            r     = results[selected_model]
            model = r["model"]

            if r["use_scaled"] and r["scaler"]:
                input_scaled = r["scaler"].transform(input_df)
                prediction   = model.predict(input_scaled)[0]
            else:
                prediction = model.predict(input_df)[0]

            prediction = max(0, prediction)

            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            col1.metric("💰 Predicted Revenue", f"PKR {prediction:,.0f}")
            col2.metric("📦 Quantity",           qty)
            col3.metric("💵 Price",              f"PKR {price:,}")

            diff = prediction - (qty * price)
            if abs(diff) > 1:
                st.caption(f"ℹ️ Note: The difference from direct calculation (Qty × Price = PKR {qty*price:,}) "
           f"is PKR {diff:,.0f} — "
           f"this is due to the model's learned patterns.")

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ─────────────────────────────────────────────
# 7. Main ML Runner
# ─────────────────────────────────────────────
def run_ml(df: pd.DataFrame):
    """
    Pura ML pipeline run karta hai.
    Call this from app.py.
    """
    st.markdown("## 🤖 Phase 4 — Machine Learning Models")

    if df.empty:
        st.warning("⚠️ First upload a CSV file in the Data Ingestion tab.")
        st.stop()

    if len(df) < 4:
        st.warning("⚠️ ML requires at least 4 records.")
        st.stop()

    # Feature engineering
    with st.spinner("⚙️ Features are engineering..."):
        df_feat, feature_cols = engineer_features(df)

    # Train models
    with st.spinner("🏋️ Models are training — please wait..."):
        results = train_all_models(df_feat, feature_cols)

    if not results:
        st.error("❌ No model was trained.")
        st.stop()

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏆 Model Comparison",
        "🎯 Actual vs Predicted",
        "📊 Feature Importance",
        "🧮 Revenue Predictor"
    ])

    with tab1:
        best_model, _ = plot_model_comparison(results)

    with tab2:
        model_choice = st.selectbox(
            "Select Model",
            list(results.keys()),
            key="avp_model"
        )
        plot_actual_vs_predicted(results, model_choice)

    with tab3:
        model_choice2 = st.selectbox(
            "Select Model",
            list(results.keys()),
            key="fi_model"
        )
        plot_feature_importance(results, feature_cols, model_choice2)

    with tab4:
        model_choice3 = st.selectbox(
            "Select Model for Prediction",
            list(results.keys()),
            key="pred_model"
        )
        revenue_predictor(results, df, feature_cols, model_choice3)