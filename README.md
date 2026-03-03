# Dynamic Pricing Prediction System

An end-to-end machine learning system that predicts optimal product prices for e-commerce sellers using historical sales data, competitor pricing across 8 platforms, seasonal trends, inventory levels, and demand patterns.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8-orange?style=flat-square&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-green?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.1-red?style=flat-square&logo=flask)

---

## Problem Statement

E-commerce sellers struggle to set optimal prices that maximize revenue while remaining competitive. This system uses machine learning to analyze historical transaction data, competitor pricing, and market trends to recommend data-driven prices.

## Dataset

**Source:** [Kaggle E-Commerce Sales Dataset](https://www.kaggle.com/datasets/thedevastator/unlock-profits-with-e-commerce-sales-data)

| File | Records | Description |
|------|---------|-------------|
| `Amazon Sale Report.csv` | 128,975 | Transaction records (Date, Amount, Qty, SKU, Category, Status, Fulfilment) |
| `May-2022.csv` | 1,330 | MRPs across 8 platforms (Amazon, Flipkart, Myntra, Ajio, Paytm, Snapdeal, Limeroad) |
| `Sale Report.csv` | 9,271 | Inventory/stock data per SKU |

**Cleaned Dataset:** 6,975 SKUs across 9 product categories, date range March–June 2022.

## Feature Engineering (24 Features)

| Category | Features | Description |
|----------|----------|-------------|
| **Sales** | `total_units_sold`, `num_orders`, `avg_qty_per_order` | Sales volume and frequency per SKU |
| **Demand** | `demand_score`, `b2b_ratio` | Demand percentile rank, B2B order ratio |
| **Competitor Pricing** | `cat_Amazon_MRP`, `cat_avg_competitor_mrp`, `cat_min/max_competitor_mrp`, `cat_mrp_spread` | Category-level MRPs from 8 platforms |
| **Discounts** | `cat_discount_amount`, `cat_discount_pct` | Historical discount patterns |
| **Inventory** | `cat_total_stock`, `cat_avg_stock`, `cat_num_skus`, `inventory_ratio` | Stock levels and stock-to-sales ratio |
| **Competitiveness** | `competitiveness_index`, `cat_price_diff_vs_competitors` | Price positioning vs market |
| **Product Attributes** | `category_encoded`, `season_encoded`, `fulfilment_encoded`, `size_encoded` | Categorical features (encoded) |

**Target Variable:** `avg_price_per_unit` (mean selling price per unit for each SKU)

## Model Comparison

Three models were trained with 5-fold cross-validation and GridSearchCV hyperparameter tuning:

| Model | MAE (Rs.) | RMSE (Rs.) | R² Score | Status |
|-------|-----------|------------|----------|--------|
| Linear Regression | 104.72 | 155.28 | 0.5868 | Baseline |
| Random Forest (Tuned) | 92.32 | 149.47 | 0.6171 | Strong |
| **XGBoost (Tuned)** | **92.24** | **148.04** | **0.6245** | **Best** |

**Best Model:** XGBoost Regressor
- Best hyperparameters: `learning_rate=0.05, max_depth=5, n_estimators=100, subsample=1.0, colsample_bytree=0.8`
- L1/L2 regularization applied to prevent overfitting

**Top Features by Importance (XGBoost):**
1. `cat_total_stock` (24.5%) — Category inventory levels
2. `cat_num_skus` (23.2%) — Number of SKU variants
3. `category_encoded` (16.5%) — Product category
4. `cat_avg_stock` (15.0%) — Average stock per SKU
5. `competitiveness_index` (9.7%) — Price positioning vs competitors

## Project Structure

```
dynamic-pricing-prediction-system/
├── data/                           # Kaggle CSV files
│   ├── Amazon Sale Report.csv
│   ├── May-2022.csv
│   └── Sale Report.csv
├── src/                            # Core ML pipeline
│   ├── data_preprocessing.py       # Data loading, cleaning, feature engineering
│   ├── model_training.py           # 3-model training with GridSearchCV
│   └── predict.py                  # Prediction utility for Flask API
├── notebooks/
│   └── exploration.py              # EDA with 15+ visualizations
├── models/                         # Saved models & metadata
│   ├── best_model.pkl
│   ├── best_model_metadata.json
│   ├── xgboost.pkl
│   ├── random_forest.pkl
│   ├── linear_regression.pkl
│   ├── feature_importances.csv
│   └── sample_products.json
├── outputs/                        # Generated charts
│   ├── 01_distribution_analysis.png
│   ├── 02_sales_trends.png
│   ├── 03_pricing_comparison.png
│   ├── 04_feature_correlations.png
│   ├── 05_category_analysis.png
│   └── 06_model_comparison.png
├── app/                            # Flask web application
│   ├── app.py                      # API server
│   ├── templates/dashboard.html    # Seller dashboard
│   └── static/css/ & js/           # Frontend assets
├── requirements.txt
└── README.md
```

## Setup & Run

### 1. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Run exploratory data analysis (optional)
```bash
python notebooks/exploration.py
# Generates 6 visualization panels in outputs/
```

### 3. Train the models
```bash
python src/model_training.py
# Trains 3 models, saves best one in models/
```

### 4. Launch the dashboard
```bash
python app/app.py
# Open http://localhost:5000
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Seller dashboard (interactive UI) |
| `/predict` | POST | Predict optimal price (JSON input/output) |
| `/api/products` | GET | Sample products from dataset |
| `/api/model-info` | GET | Model type, metrics, features |

### Example API Request
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"amazon_mrp": 2295, "avg_competitor_mrp": 2200, "total_units_sold": 50, "num_orders": 30, "total_stock": 500, "category_encoded": 3}'
```

## Tech Stack

- **Python 3.10+** — Core language
- **Pandas / NumPy** — Data manipulation and numerical computing
- **Scikit-learn** — Linear Regression, Random Forest, StandardScaler, GridSearchCV
- **XGBoost** — Gradient boosted trees (best performer)
- **Matplotlib / Seaborn** — Data visualization and EDA
- **Flask** — REST API and web server
- **Joblib** — Model serialization

## Potential Improvements

- Incorporate real-time competitor price tracking via web scraping
- Add time-series features (moving averages, lag features)
- Implement A/B testing framework for price recommendations
- Deploy to cloud (AWS/GCP) with CI/CD pipeline
- Add more advanced models (LightGBM, Neural Networks)
