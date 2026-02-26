import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .price-box {
        padding: 25px; border-radius: 15px;
        text-align: center; font-size: 28px; font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; margin: 15px 0; box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .metric-card {
        background: white; padding: 20px; border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); text-align: center;
        border-left: 4px solid #667eea;
    }
    .insight-box {
        background: #e8f4fd; padding: 15px; border-radius: 10px;
        border-left: 4px solid #2196F3; margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Load & preprocess Kaggle dataset ────────────────────────────────────────
@st.cache_data
def load_data():
    if not os.path.exists("train.csv"):
        st.error("❌ train.csv not found! Please upload it from Kaggle. See the instructions in the sidebar.")
        return None

    df = pd.read_csv("train.csv")

    # Select most important features
    features = [
        "GrLivArea", "BedroomAbvGr", "FullBath", "HalfBath",
        "TotRmsAbvGrd", "GarageCars", "GarageArea", "YearBuilt",
        "YearRemodAdd", "OverallQual", "OverallCond",
        "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
        "Neighborhood", "HouseStyle", "SaleCondition",
        "SalePrice"
    ]
    df = df[[f for f in features if f in df.columns]].copy()

    # Feature engineering
    df["HouseAge"]    = 2024 - df["YearBuilt"]
    df["RemodAge"]    = 2024 - df["YearRemodAdd"]
    df["TotalBath"]   = df["FullBath"] + 0.5 * df["HalfBath"]
    df["TotalSF"]     = df["GrLivArea"] + df["TotalBsmtSF"].fillna(0)
    df["PricePerSF"]  = df["SalePrice"] / df["GrLivArea"]

    # Encode categoricals
    for col in ["Neighborhood", "HouseStyle", "SaleCondition"]:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    df = df.dropna(subset=["SalePrice"])
    df = df.fillna(df.median(numeric_only=True))
    return df

# ── Train models ─────────────────────────────────────────────────────────────
MODEL_PATH = "house_models.pkl"

@st.cache_resource
def train_models(df):
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

    feature_cols = [c for c in df.columns if c not in
                    ["SalePrice", "PricePerSF", "YearBuilt", "YearRemodAdd", "HalfBath"]]
    X = df[feature_cols]
    y = df["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Random Forest":        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":    GradientBoostingRegressor(n_estimators=200, random_state=42),
        "Ridge Regression":     Ridge(alpha=10),
        "Linear Regression":    LinearRegression(),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds  = model.predict(X_test)
        rmse   = np.sqrt(mean_squared_error(y_test, preds))
        mae    = mean_absolute_error(y_test, preds)
        r2     = r2_score(y_test, preds)
        results[name] = {
            "model": model, "rmse": rmse, "mae": mae, "r2": r2,
            "preds": preds, "y_test": y_test,
        }

    best_name  = max(results, key=lambda k: results[k]["r2"])
    output = {
        "results":       results,
        "best_model":    results[best_name]["model"],
        "best_name":     best_name,
        "feature_cols":  feature_cols,
        "X_train":       X_train,
        "X_test":        X_test,
        "y_train":       y_train,
        "y_test":        y_test,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(output, f)
    return output

# ── Helper: format price ─────────────────────────────────────────────────────
def fmt(price):
    return f"${price:,.0f}"

# ── Main App ─────────────────────────────────────────────────────────────────
def main():
    st.title("🏠 House Price Prediction")
    st.markdown("**Advanced ML model** predicting house prices using the Kaggle Ames Housing Dataset")
    st.markdown("---")

    # ── Sidebar instructions ─────────────────────────────────────────────────
    with st.sidebar:
        st.header("📥 Dataset Setup")
        st.markdown("""
**How to get the dataset:**
1. Go to [kaggle.com/c/house-prices-advanced-regression-techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
2. Download **train.csv**
3. Place it in your project folder
4. Restart the app

**Project folder:**
```
house_price_project/
├── app.py
├── requirements.txt
├── README.md
└── train.csv  ← place here
```
""")
        st.markdown("---")
        st.markdown("**Tech Stack:**")
        st.markdown("Random Forest · Gradient Boosting · Ridge · Linear Regression")

    df = load_data()
    if df is None:
        st.warning("👆 Please follow the dataset setup instructions in the sidebar to get started.")
        st.markdown("""
### 📥 Quick Setup Guide:
1. Go to **https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data**
2. Sign in to Kaggle (free account)
3. Download **train.csv**
4. Place it in your `house_price_project` folder
5. Restart the app with `streamlit run app.py`
""")
        return

    model_data = train_models(df)

    # ── Sidebar model performance ────────────────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        st.header("📊 Model Performance")
        for name, res in model_data["results"].items():
            icon = "🏆" if name == model_data["best_name"] else "📈"
            st.markdown(f"**{icon} {name}**")
            st.markdown(f"R² Score: `{res['r2']:.3f}` | RMSE: `{fmt(res['rmse'])}`")
            st.progress(max(0, res["r2"]))

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Predict Price", "📊 Data Exploration",
        "🤖 Model Comparison", "📈 Feature Importance"
    ])

    # ── Tab 1: Predict ───────────────────────────────────────────────────────
    with tab1:
        st.subheader("Enter House Details to Predict Price")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**🏗️ Size & Structure**")
            GrLivArea    = st.slider("Above Ground Living Area (sqft)", 500,  5000, 1500)
            TotalBsmtSF  = st.slider("Basement Area (sqft)",            0,    3000, 800)
            FirstFlrSF   = st.slider("1st Floor Area (sqft)",           500,  4000, 1200)
            SecondFlrSF  = st.slider("2nd Floor Area (sqft)",           0,    2000, 0)

        with col2:
            st.markdown("**🛏️ Rooms & Quality**")
            BedroomAbvGr = st.selectbox("Bedrooms",      [1,2,3,4,5,6], index=2)
            FullBath     = st.selectbox("Full Bathrooms",[1,2,3,4],     index=1)
            TotRmsAbvGrd = st.selectbox("Total Rooms",   list(range(4,15)), index=3)
            OverallQual  = st.slider("Overall Quality (1-10)", 1, 10, 7)
            OverallCond  = st.slider("Overall Condition (1-10)",1,10, 5)

        with col3:
            st.markdown("**🚗 Garage & Age**")
            GarageCars  = st.selectbox("Garage Capacity (cars)", [0,1,2,3,4], index=2)
            GarageArea  = st.slider("Garage Area (sqft)", 0, 1500, 480)
            YearBuilt   = st.slider("Year Built", 1870, 2024, 2000)
            YearRemod   = st.slider("Year Remodelled", 1950, 2024, 2005)
            Neighborhood= st.slider("Neighborhood Index (0-24)", 0, 24, 12)

        # Build input
        HouseAge  = 2024 - YearBuilt
        RemodAge  = 2024 - YearRemod
        TotalBath = FullBath + 0.5
        TotalSF   = GrLivArea + TotalBsmtSF

        input_dict = {
            "GrLivArea": GrLivArea, "BedroomAbvGr": BedroomAbvGr,
            "FullBath": FullBath, "TotRmsAbvGrd": TotRmsAbvGrd,
            "GarageCars": GarageCars, "GarageArea": GarageArea,
            "OverallQual": OverallQual, "OverallCond": OverallCond,
            "TotalBsmtSF": TotalBsmtSF, "1stFlrSF": FirstFlrSF,
            "2ndFlrSF": SecondFlrSF, "Neighborhood": Neighborhood,
            "HouseStyle": 1, "SaleCondition": 4,
            "HouseAge": HouseAge, "RemodAge": RemodAge,
            "TotalBath": TotalBath, "TotalSF": TotalSF,
        }
        input_df = pd.DataFrame([input_dict])[model_data["feature_cols"]]

        if st.button("🔮 Predict House Price", use_container_width=True, type="primary"):
            pred = model_data["best_model"].predict(input_df)[0]

            # Confidence range ±10%
            low  = pred * 0.90
            high = pred * 1.10

            st.markdown(
                f'<div class="price-box">🏠 Predicted Price: {fmt(pred)}</div>',
                unsafe_allow_html=True
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="metric-card"><h4>📉 Low Estimate</h4><h3>{fmt(low)}</h3></div>',
                            unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><h4>🎯 Predicted</h4><h3>{fmt(pred)}</h3></div>',
                            unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card"><h4>📈 High Estimate</h4><h3>{fmt(high)}</h3></div>',
                            unsafe_allow_html=True)

            # Price breakdown bar
            fig, ax = plt.subplots(figsize=(8, 1.5))
            ax.barh(["Price Range"], [high - low], left=[low], color="#667eea", height=0.4)
            ax.axvline(pred, color="white", linewidth=2, linestyle="--")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
            ax.set_xlim(low * 0.95, high * 1.05)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.set_title(f"Price Range: {fmt(low)} — {fmt(high)}")
            plt.tight_layout()
            st.pyplot(fig)

            # Key insights
            price_per_sqft = pred / GrLivArea
            st.markdown(f"""
<div class="insight-box">
💡 <b>Key Insights:</b><br>
• Price per sqft: <b>{fmt(price_per_sqft)}</b><br>
• Model used: <b>{model_data['best_name']}</b> (best performing)<br>
• House age: <b>{HouseAge} years</b> | Total area: <b>{TotalSF:,} sqft</b>
</div>
""", unsafe_allow_html=True)

    # ── Tab 2: Data Exploration ──────────────────────────────────────────────
    with tab2:
        st.subheader("Explore the Dataset")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="metric-card"><h4>🏘️ Total Houses</h4><h3>{len(df):,}</h3></div>',
                        unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><h4>💰 Avg Price</h4><h3>{fmt(df["SalePrice"].mean())}</h3></div>',
                        unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><h4>📈 Max Price</h4><h3>{fmt(df["SalePrice"].max())}</h3></div>',
                        unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card"><h4>📉 Min Price</h4><h3>{fmt(df["SalePrice"].min())}</h3></div>',
                        unsafe_allow_html=True)

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            # Price distribution
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df["SalePrice"] / 1000, bins=40, color="#667eea", edgecolor="white", alpha=0.8)
            ax.set_xlabel("Sale Price ($000s)")
            ax.set_ylabel("Count")
            ax.set_title("House Price Distribution")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            # Price vs Quality
            fig, ax = plt.subplots(figsize=(6, 4))
            qual_avg = df.groupby("OverallQual")["SalePrice"].mean() / 1000
            ax.bar(qual_avg.index, qual_avg.values, color="#764ba2", edgecolor="white")
            ax.set_xlabel("Overall Quality (1-10)")
            ax.set_ylabel("Avg Price ($000s)")
            ax.set_title("Quality vs Average Price")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        col3, col4 = st.columns(2)
        with col3:
            # Price vs Living Area scatter
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(df["GrLivArea"], df["SalePrice"] / 1000,
                       alpha=0.3, color="#667eea", s=10)
            ax.set_xlabel("Living Area (sqft)")
            ax.set_ylabel("Sale Price ($000s)")
            ax.set_title("Living Area vs Sale Price")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        with col4:
            # House age vs price
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(df["HouseAge"], df["SalePrice"] / 1000,
                       alpha=0.3, color="#764ba2", s=10)
            ax.set_xlabel("House Age (years)")
            ax.set_ylabel("Sale Price ($000s)")
            ax.set_title("House Age vs Sale Price")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("#### 📋 Sample Data")
        st.dataframe(df.head(10), use_container_width=True)

    # ── Tab 3: Model Comparison ──────────────────────────────────────────────
    with tab3:
        st.subheader("Compare All 4 Models")

        # Summary table
        summary = []
        for name, res in model_data["results"].items():
            summary.append({
                "Model": name,
                "R² Score": f"{res['r2']:.4f}",
                "RMSE": fmt(res["rmse"]),
                "MAE":  fmt(res["mae"]),
                "Rating": "🏆 Best" if name == model_data["best_name"] else "✅ Good"
            })
        st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            # R² comparison
            fig, ax = plt.subplots(figsize=(6, 4))
            names  = list(model_data["results"].keys())
            r2s    = [model_data["results"][n]["r2"] for n in names]
            colors = ["#667eea" if n == model_data["best_name"] else "#adb5bd" for n in names]
            ax.barh(names, r2s, color=colors)
            ax.set_xlabel("R² Score")
            ax.set_title("R² Score Comparison (higher = better)")
            ax.set_xlim(0, 1)
            for i, v in enumerate(r2s):
                ax.text(v + 0.01, i, f"{v:.3f}", va="center")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            # Actual vs predicted (best model)
            best = model_data["best_name"]
            fig, ax = plt.subplots(figsize=(6, 4))
            y_test = model_data["results"][best]["y_test"]
            preds  = model_data["results"][best]["preds"]
            ax.scatter(y_test / 1000, preds / 1000, alpha=0.3, color="#667eea", s=10)
            mn = min(y_test.min(), preds.min()) / 1000
            mx = max(y_test.max(), preds.max()) / 1000
            ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect prediction")
            ax.set_xlabel("Actual Price ($000s)")
            ax.set_ylabel("Predicted Price ($000s)")
            ax.set_title(f"Actual vs Predicted — {best}")
            ax.legend()
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

    # ── Tab 4: Feature Importance ────────────────────────────────────────────
    with tab4:
        st.subheader("Which Features Matter Most?")

        best_model = model_data["best_model"]
        feat_cols  = model_data["feature_cols"]

        if hasattr(best_model, "feature_importances_"):
            importances = best_model.feature_importances_
            fi_df = pd.DataFrame({
                "Feature":    feat_cols,
                "Importance": importances
            }).sort_values("Importance", ascending=True).tail(15)

            fig, ax = plt.subplots(figsize=(8, 6))
            colors = ["#667eea" if i >= len(fi_df) - 3 else "#adb5bd"
                      for i in range(len(fi_df))]
            ax.barh(fi_df["Feature"], fi_df["Importance"], color=colors)
            ax.set_xlabel("Importance Score")
            ax.set_title(f"Top 15 Feature Importances — {model_data['best_name']}")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

            top3 = fi_df.tail(3)["Feature"].tolist()[::-1]
            st.markdown(f"""
<div class="insight-box">
🔍 <b>Top 3 most important factors for house price:</b><br>
1. <b>{top3[0]}</b><br>
2. <b>{top3[1]}</b><br>
3. <b>{top3[2]}</b>
</div>
""", unsafe_allow_html=True)

        # Correlation heatmap
        st.markdown("#### Correlation with Sale Price")
        num_cols = ["GrLivArea","OverallQual","TotalSF","GarageCars",
                    "TotalBath","HouseAge","BedroomAbvGr","SalePrice"]
        corr = df[[c for c in num_cols if c in df.columns]].corr()["SalePrice"].drop("SalePrice").sort_values()

        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ["#dc3545" if v < 0 else "#28a745" for v in corr.values]
        ax.barh(corr.index, corr.values, color=colors)
        ax.set_xlabel("Correlation with Sale Price")
        ax.set_title("Feature Correlation with Sale Price")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

if __name__ == "__main__":
    main()
