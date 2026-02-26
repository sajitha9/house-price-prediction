# 🏠 House Price Prediction — End-to-End ML Project

An advanced Machine Learning web app that predicts house prices using
the **Kaggle Ames Housing Dataset** with 4 models, interactive charts,
and feature importance analysis.

---

## 📁 Project Structure

```
house_price_project/
├── app.py              ← Main Streamlit web application
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── train.csv           ← Kaggle dataset (you download this)
```

---

## 📥 Step 1 — Download the Dataset from Kaggle

1. Go to: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
2. Sign in to Kaggle (free account)
3. Click **"Download All"** or just download **train.csv**
4. Place **train.csv** inside your `house_price_project` folder

---

## 🚀 Step 2 — Run the App

```bash
cd Desktop\house_price_project
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open browser at: **http://localhost:8501**

---

## 🧠 What This Project Covers

| Concept | Where Used |
|---|---|
| Feature Engineering | HouseAge, TotalSF, TotalBath |
| Label Encoding | Neighborhood, HouseStyle |
| Missing Value Imputation | Median imputation |
| 4 ML Models | Random Forest, Gradient Boosting, Ridge, Linear |
| Model Comparison | R², RMSE, MAE |
| Feature Importance | Random Forest importances |
| Correlation Analysis | Heatmap of features vs price |
| Model Persistence | pickle save/load |
| Web UI | Streamlit with 4 tabs |

---

## 🎯 App Features

### Tab 1 — Predict Price
- Adjust house features with sliders
- Get instant price prediction
- See low/high estimate range
- Price per sqft insight

### Tab 2 — Data Exploration
- Price distribution chart
- Quality vs Price bar chart
- Living Area vs Price scatter
- House Age vs Price scatter
- Sample data table

### Tab 3 — Model Comparison
- R² score comparison
- RMSE and MAE for all 4 models
- Actual vs Predicted scatter plot

### Tab 4 — Feature Importance
- Top 15 most important features
- Correlation heatmap with sale price

---

## 📊 Models Used

| Model | Strength |
|---|---|
| Random Forest | Handles non-linearity, robust |
| Gradient Boosting | Best accuracy for tabular data |
| Ridge Regression | Fast, handles multicollinearity |
| Linear Regression | Simple baseline |

---

Happy Learning! 🎓
