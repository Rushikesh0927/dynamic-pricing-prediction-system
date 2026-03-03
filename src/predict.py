"""
=============================================================================
Prediction Utility Module - Dynamic Pricing Prediction System
=============================================================================
This module loads the best trained model from disk and generates price
predictions for new product inputs.

Used by:
  - app/app.py (Flask API) to serve real-time predictions via /predict
  - Can also be used standalone for batch predictions

Model artifacts loaded from models/ directory:
  - best_model.pkl           - Trained ML model (XGBoost/RF/LinearRegression)
  - best_model_metadata.json - Feature columns, metrics, model type
  - best_model_scaler.pkl    - StandardScaler (only for Linear Regression)

Author: Eleti Saikiran Reddy
=============================================================================
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')


def load_model(model_name='best_model'):
    """
    Load a saved model, its metadata, and optional scaler from disk.
    
    Args:
        model_name: Name of the model file (without extension).
                    Default 'best_model' loads the best performing model.
    
    Returns:
        tuple: (model, metadata_dict, scaler_or_None)
    
    Raises:
        FileNotFoundError: If model .pkl file doesn't exist.
    """
    model_path = os.path.join(MODELS_DIR, f'{model_name}.pkl')
    metadata_path = os.path.join(MODELS_DIR, f'{model_name}_metadata.json')
    scaler_path = os.path.join(MODELS_DIR, f'{model_name}_scaler.pkl')

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run model_training.py first."
        )

    model = joblib.load(model_path)

    # Load metadata (contains feature columns, metrics, model type)
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

    # Load scaler if exists (Linear Regression needs feature scaling)
    scaler = None
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)

    return model, metadata, scaler


def predict_price(input_data, model_name='best_model'):
    """
    Predict the optimal selling price for a product given its features.
    
    This function:
    1. Loads the trained model from disk
    2. Aligns input features with the model's expected feature order
    3. Fills any missing features with 0 (safe default)
    4. Applies feature scaling if the model requires it
    5. Returns the predicted price along with model performance metrics
    
    Args:
        input_data: dict mapping feature names to values, e.g.:
            {
                'total_units_sold': 50,
                'cat_Amazon MRP': 2295,
                'cat_avg_competitor_mrp': 2200,
                'competitiveness_index': 1.04,
                'category_encoded': 1,
                ...
            }
        model_name: which saved model to use ('best_model' by default)
    
    Returns:
        dict with:
            - predicted_price: float (recommended selling price in Rs.)
            - model_type: str (e.g. 'XGBRegressor', 'RandomForestRegressor')
            - model_metrics: dict with r2, mae, rmse from training
            - features_used: list of feature column names
    """
    model, metadata, scaler = load_model(model_name)

    feature_cols = metadata.get('feature_columns', [])

    # Create a dataframe with the input data, matching the model's feature order
    input_df = pd.DataFrame([input_data])

    # Fill missing features with 0 (model was trained with these columns)
    for col in feature_cols:
        if col not in input_df.columns:
            input_df[col] = 0

    # Select only the feature columns in the exact order the model expects
    X = input_df[feature_cols].fillna(0)

    # Apply StandardScaler if the model uses one (Linear Regression)
    if scaler is not None:
        X = scaler.transform(X)

    # Generate prediction
    predicted_price = model.predict(X)[0]

    # Ensure price is non-negative
    predicted_price = max(float(predicted_price), 0)

    return {
        'predicted_price': round(predicted_price, 2),
        'model_type': metadata.get('model_type', 'Unknown'),
        'model_metrics': metadata.get('metrics', {}),
        'features_used': feature_cols
    }


def get_model_info(model_name='best_model'):
    """
    Get metadata about the saved model (type, metrics, features).
    Used by the Flask API's /api/model-info endpoint.
    """
    metadata_path = os.path.join(MODELS_DIR, f'{model_name}_metadata.json')

    if not os.path.exists(metadata_path):
        return None

    with open(metadata_path, 'r') as f:
        return json.load(f)


def get_sample_products():
    """
    Load sample products saved during training for the dashboard.
    These are real products from the dataset with their features.
    """
    sample_path = os.path.join(MODELS_DIR, 'sample_products.json')
    if os.path.exists(sample_path):
        with open(sample_path, 'r') as f:
            return json.load(f)
    return []


if __name__ == '__main__':
    # Test prediction with sample input matching the trained features
    sample_input = {
        'total_units_sold': 50,
        'num_orders': 30,
        'avg_qty_per_order': 1.67,
        'b2b_ratio': 0.05,
        'cat_Amazon MRP': 2295,
        'cat_avg_competitor_mrp': 2200,
        'cat_min_competitor_mrp': 2100,
        'cat_max_competitor_mrp': 2295,
        'cat_mrp_spread': 195,
        'cat_price_diff_vs_competitors': 95,
        'cat_discount_amount': 117,
        'cat_discount_pct': 5.1,
        'cat_Weight': 0.3,
        'cat_total_stock': 500,
        'cat_avg_stock': 30,
        'cat_num_skus': 100,
        'demand_score': 0.65,
        'inventory_ratio': 10.0,
        'competitiveness_index': 1.04,
        'orders_per_variant': 0.3,
        'category_encoded': 3,
        'season_encoded': 2,
        'fulfilment_encoded': 1,
        'size_encoded': 3,
    }

    result = predict_price(sample_input)
    print(f"\nPredicted Optimal Price: Rs.{result['predicted_price']}")
    print(f"Model Type: {result['model_type']}")
    print(f"Model R2: {result['model_metrics'].get('r2', 'N/A')}")
    print(f"Model MAE: Rs.{result['model_metrics'].get('mae', 'N/A')}")
