<div align="center">

# 🏡 Dream House Price Predictor

**End-to-end ML pipeline that predicts house sale prices (Ames, Iowa) with R² 0.93 and 8.4% mean absolute percentage error on a held-out test set — XGBoost, per-prediction explanations, deployed on Streamlit.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

[🚀 Live Demo](https://dream-house-price-predictor-hcur6dgftu5zupndxebvb4.streamlit.app) · [📂 Source Code](https://github.com/syedibrahimdev/Dream-House-Price-Predictor) · [📊 Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)

</div>

---

## 🧐 The Problem

Real estate pricing is opaque — buyers and sellers rarely know if a price is fair. This project builds a production-ready ML pipeline that takes 79 house features and predicts the sale price, while also explaining *why* the model made each prediction using SHAP contributions.

---

## 🖼️ Demo

![Streamlit App Interface](images/demo_01.png)
![Streamlit App Interface](images/demo_02.png)

---

## 📊 Model Performance

Hold-out test set: 292 houses (20%, `random_state=42`), never used for tuning. Reproduce with `python -m src.evaluate`.

| Model | R² | RMSE | MAE | MAPE |
|-------|----|------|-----|------|
| Mean price (baseline) | −0.04 | $75,775 | $57,012 | 34.9% |
| Linear regression | 0.913 | $21,882 | $15,541 | 9.6% |
| Ridge (α=1) | 0.922 | $20,752 | $14,786 | 9.1% |
| Lasso (α=0.001) | 0.932 | $19,360 | $13,999 | 8.7% |
| **XGBoost (tuned, deployed)** | **0.932** | **$19,335** | **$14,154** | **8.4%** |

- Tuning: `RandomizedSearchCV`, 10 candidates × 3-fold CV (30 fits) on the training split; best CV R² 0.910 (log scale). Best params: `n_estimators=1500, learning_rate=0.01, max_depth=3, subsample=0.6, colsample_bytree=0.6`.
- **Honest read:** tuned XGBoost is essentially tied with a regularised linear model (Lasso). On this dataset, with a log-price target and good features, a linear model captures most of the signal; XGBoost's edge is in MAPE (8.4% vs 8.7%), not R².
- R² is not "accuracy" — earlier versions of this README called it "93% accuracy".

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧹 Data Cleaning | Missing value imputation, outlier removal (>4000 sqft low-price houses) |
| 🔧 Feature Engineering | Created `TotalBath`, `HouseAge`, `TotalPorchSF` to capture hidden patterns |
| ⚙️ Sklearn Pipeline | `ColumnTransformer` fits scaling + encoding on the training split only. (Note: notebook 02 imputes a few columns before the split — a minor leak, kept for reproducibility of the saved model.) |
| 🤖 XGBoost Model | Tuned with `RandomizedSearchCV` across 1500 estimators |
| 📉 Explanations | Per-prediction feature contributions (XGBoost's built-in TreeSHAP), with one-hot columns grouped back to e.g. `Neighborhood` |
| 🌐 Streamlit App | Interactive UI — input house features, get price estimate instantly |

---

## 🏗️ ML Pipeline
📂 Raw Data (1460 samples, 81 features)

│

▼

┌──────────────────────┐

│  01_EDA.ipynb        │  ← Distribution analysis, correlation heatmap,

│                      │    outlier detection, missing value audit

└──────────┬───────────┘

│

▼

┌──────────────────────┐

│  02_Preprocessing    │  ← Imputation, encoding, feature engineering

│  .ipynb              │    (TotalBath, HouseAge, TotalPorchSF)

└──────────┬───────────┘

│

▼

┌──────────────────────┐

│  03_Modeling.ipynb   │  ← Baseline models (Linear, Ridge, Lasso, RF)

│                      │    Sklearn Pipeline + ColumnTransformer

└──────────┬───────────┘

│

▼

┌──────────────────────┐

│  04_Model_Tuning     │  ← RandomizedSearchCV on XGBoost

│  .ipynb              │    R²=0.93, RMSE=$19.3K, MAPE 8.4%

└──────────┬───────────┘

│

▼

┌──────────────────────┐

│  model.joblib        │  ← Saved model artifact

└──────────┬───────────┘

│

▼

┌──────────────────────┐

│  app.py              │  ← Streamlit UI: input features → price prediction

└──────────────────────┘

---

## 📂 Dataset

- **Source:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)
- **Size:** 1,460 houses, 81 columns (1,458 after removing 2 outliers); sales from 2006–2010, so app predictions are in those years' dollars
- **Top features** (mean |SHAP contribution| on the test set): `OverallQual`, `GrLivArea`, `TotalBath`, `HouseAge`, `TotalBsmtSF`, `RemodAge`, `OverallCond`, `GarageArea`

---

## 📁 Project Structure
Dream-House-Price-Predictor/

│

├── data/

│   ├── raw/                      # Original Kaggle dataset

│   └── processed/                # Cleaned data ready for training

│

├── notebooks/

│   ├── 01_EDA.ipynb              # Exploratory Data Analysis

│   ├── 02_Preprocessing.ipynb    # Cleaning & feature engineering

│   ├── 03_Modeling.ipynb         # Baseline model comparison

│   └── 04_Model_Tuning.ipynb     # XGBoost hyperparameter tuning

│

├── src/

│   ├── preprocessing.py          # Modular feature engineering logic

│   ├── evaluate.py               # Reproduces the metrics table (no retraining)

│   ├── explain.py                # Per-prediction feature contributions

│   └── train_pipeline.py         # Retrains on ALL rows → models/model_full_data.joblib

│

├── models/

│   └── model.joblib              # Deployed XGBoost pipeline (trained on the 80% split)

│

├── images/

│   ├── demo_01.png

│   └── demo_02.png

│

├── app.py                        # Streamlit web application

├── requirements.txt              # Python dependencies

└── README.md

---

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/syedibrahimdev/Dream-House-Price-Predictor.git
cd Dream-House-Price-Predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py

# Reproduce the metrics / run tests
python -m src.evaluate
pip install -r requirements-dev.txt && pytest
```

`src/train_pipeline.py` retrains on all rows with no hold-out and writes `models/model_full_data.joblib`; it does not replace the evaluated `models/model.joblib`.

App opens at `http://localhost:8501`

---

## 🔧 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| ML Pipeline | Scikit-Learn (Pipeline + ColumnTransformer) |
| Model | XGBoost |
| Explainability | XGBoost TreeSHAP contributions |
| Deployment | Streamlit |
| Model Saving | Joblib |

---

## 🗺️ Roadmap

- [x] EDA & data cleaning
- [x] Feature engineering pipeline
- [x] XGBoost model with hyperparameter tuning
- [x] Streamlit web app
- [x] Per-prediction explanation in app
- [x] Deploy to Streamlit Cloud
- [ ] Add confidence intervals to predictions

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first.

---

## 👨‍💻 Author

**Syed Ibrahim Ahmed**
[![GitHub](https://img.shields.io/badge/GitHub-syedibrahimdev-181717?style=flat&logo=github)](https://github.com/syedibrahimdev)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=flat&logo=linkedin)](https://www.linkedin.com/in/syed-ibrahim-ahmed/)

---

<div align="center">
  <sub>Built to understand how ML models make real-world decisions</sub>
</div>
