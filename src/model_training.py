"""
=============================================================================
Model Training Module - Dynamic Pricing Prediction System
=============================================================================
Trains and compares three ML models for price prediction:
  1. Linear Regression     - Baseline model (simple, interpretable)
  2. Random Forest         - Ensemble decision trees + GridSearchCV tuning
  3. XGBoost Regressor     - Gradient boosted trees (often best performer)

Process:
  - Loads and preprocesses the Kaggle e-commerce dataset
  - Splits into 80/20 train/test sets
  - Trains all three models with cross-validation
  - Performs hyperparameter tuning via GridSearchCV
  - Compares models on MAE, RMSE, and R2 score
  - Saves the best model, metadata, and sample products for the dashboard

Author: Eleti Saikiran Reddy
=============================================================================
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# XGBoost (advanced gradient boosting)
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost not installed. Install with: pip install xgboost")

warnings.filterwarnings('ignore')

# Add parent dir to path so we can import our src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import prepare_training_data, merge_and_engineer_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate a trained model on the test set.
    
    Returns a dict with MAE, RMSE, and R2 metrics.
    
    MAE  = Mean Absolute Error (avg prediction error in Rs.)
    RMSE = Root Mean Squared Error (penalizes larger errors)
    R2   = Coefficient of Determination (1.0 = perfect, 0.0 = baseline)
    """
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n{'=' * 50}")
    print(f"  {model_name} - Evaluation Results")
    print(f"{'=' * 50}")
    print(f"  MAE  (Mean Absolute Error):  Rs.{mae:.2f}")
    print(f"  RMSE (Root Mean Sq Error):   Rs.{rmse:.2f}")
    print(f"  R2   (Coefficient of Det.):  {r2:.4f}")
    print(f"{'=' * 50}")

    return {'mae': round(mae, 2), 'rmse': round(rmse, 2), 'r2': round(r2, 4)}


def train_linear_regression(X_train, X_test, y_train, y_test):
    """
    Train a Linear Regression model (baseline).
    
    Why Linear Regression?
    - Serves as a baseline to compare against ensemble methods.
    - Fast to train, easy to interpret.
    - Feature scaling (StandardScaler) required for coefficient comparison.
    """
    print("\n>> Training Linear Regression (Baseline)...")

    # Scale features for Linear Regression (important for regularization & coefficients)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # 5-fold cross-validation to check for overfitting
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
    print(f"  Cross-Validation R2 scores: {cv_scores.round(4)}")
    print(f"  Mean CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    metrics = evaluate_model(model, X_test_scaled, y_test, "Linear Regression")

    return model, scaler, metrics


def train_random_forest(X_train, X_test, y_train, y_test):
    """
    Train a Random Forest Regressor with GridSearchCV hyperparameter tuning.
    
    Why Random Forest?
    - Handles non-linear relationships between pricing features.
    - Robust to outliers and mixed feature types.
    - Provides feature importance rankings for interpretability.
    - GridSearchCV finds optimal hyperparameters via exhaustive search.
    """
    print("\n>> Training Random Forest Regressor (with GridSearchCV)...")

    # Hyperparameter search space
    param_grid = {
        'n_estimators': [100, 200],       # Number of trees in the forest
        'max_depth': [10, 20, None],      # Max tree depth (None=unlimited)
        'min_samples_split': [2, 5],      # Min samples to split a node
        'min_samples_leaf': [1, 2],       # Min samples at leaf node
    }

    rf = RandomForestRegressor(random_state=42, n_jobs=-1)

    # GridSearchCV: exhaustive search over hyperparameter combinations
    # cv=5: 5-fold cross-validation on training data
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print(f"\n  Best Parameters: {grid_search.best_params_}")
    print(f"  Best CV R2: {grid_search.best_score_:.4f}")

    # Cross-validation on best model
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='r2')
    print(f"  Cross-Validation R2 scores: {cv_scores.round(4)}")
    print(f"  Mean CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    metrics = evaluate_model(best_model, X_test, y_test, "Random Forest (Tuned)")

    # Feature importance analysis
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n[*] Top 10 Feature Importances:")
    for _, row in feature_importance.head(10).iterrows():
        bar = '#' * int(row['importance'] * 50)
        print(f"  {row['feature']:30s} {row['importance']:.4f} {bar}")

    return best_model, feature_importance, metrics


def train_xgboost(X_train, X_test, y_train, y_test):
    """
    Train an XGBoost Regressor with GridSearchCV hyperparameter tuning.
    
    Why XGBoost?
    - State-of-the-art gradient boosting algorithm.
    - Typically outperforms Random Forest on structured/tabular data.
    - Built-in regularization (L1/L2) prevents overfitting.
    - Handles missing values natively.
    - Widely used in industry & Kaggle competitions.
    """
    if not XGBOOST_AVAILABLE:
        print("\n[SKIP] XGBoost not available. Install with: pip install xgboost")
        return None, None, None

    print("\n>> Training XGBoost Regressor (with GridSearchCV)...")

    # Hyperparameter search space
    param_grid = {
        'n_estimators': [100, 200, 300],       # Number of boosting rounds
        'max_depth': [3, 5, 7],                # Max tree depth
        'learning_rate': [0.05, 0.1, 0.2],     # Step size shrinkage
        'subsample': [0.8, 1.0],               # Fraction of samples per tree
        'colsample_bytree': [0.8, 1.0],        # Fraction of features per tree
    }

    xgb = XGBRegressor(
        random_state=42,
        n_jobs=-1,
        verbosity=0,        # Suppress XGBoost warnings
        reg_alpha=0.1,      # L1 regularization
        reg_lambda=1.0,     # L2 regularization
    )

    # GridSearchCV: find best hyperparameters
    grid_search = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print(f"\n  Best Parameters: {grid_search.best_params_}")
    print(f"  Best CV R2: {grid_search.best_score_:.4f}")

    # Cross-validation on best model
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='r2')
    print(f"  Cross-Validation R2 scores: {cv_scores.round(4)}")
    print(f"  Mean CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    metrics = evaluate_model(best_model, X_test, y_test, "XGBoost (Tuned)")

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n[*] Top 10 Feature Importances (XGBoost):")
    for _, row in feature_importance.head(10).iterrows():
        bar = '#' * int(row['importance'] * 50)
        print(f"  {row['feature']:30s} {row['importance']:.4f} {bar}")

    return best_model, feature_importance, metrics


def save_model(model, scaler, feature_cols, metrics, model_name='best_model'):
    """
    Save a trained model, its scaler, and metadata to disk.
    
    Files saved:
    - <model_name>.pkl          - The trained model (joblib serialized)
    - <model_name>_scaler.pkl   - StandardScaler (if applicable)
    - <model_name>_metadata.json - Feature columns, metrics, model type
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Save model
    model_path = os.path.join(MODELS_DIR, f'{model_name}.pkl')
    joblib.dump(model, model_path)
    print(f"\n[SAVED] Model saved to: {model_path}")

    # Save scaler (only for models that need scaling, like Linear Regression)
    if scaler is not None:
        scaler_path = os.path.join(MODELS_DIR, f'{model_name}_scaler.pkl')
        joblib.dump(scaler, scaler_path)
        print(f"[SAVED] Scaler saved to: {scaler_path}")

    # Save metadata for the Flask API to load
    metadata = {
        'model_name': model_name,
        'feature_columns': feature_cols,
        'metrics': metrics,
        'model_type': type(model).__name__,
    }
    metadata_path = os.path.join(MODELS_DIR, f'{model_name}_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"[SAVED] Metadata saved to: {metadata_path}")

    return model_path


def generate_model_comparison_chart(all_metrics):
    """Generate a visual model comparison chart and save it."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        os.makedirs(OUTPUTS_DIR, exist_ok=True)

        models = list(all_metrics.keys())
        mae_vals = [all_metrics[m]['mae'] for m in models]
        rmse_vals = [all_metrics[m]['rmse'] for m in models]
        r2_vals = [all_metrics[m]['r2'] for m in models]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

        colors = ['#6366f1', '#a855f7', '#06b6d4', '#10b981'][:len(models)]

        # MAE comparison
        axes[0].bar(models, mae_vals, color=colors, alpha=0.8, edgecolor='white')
        axes[0].set_title('MAE (Lower = Better)', fontweight='bold')
        axes[0].set_ylabel('Rs.')
        for i, v in enumerate(mae_vals):
            axes[0].text(i, v + 1, f'Rs.{v:.1f}', ha='center', fontweight='bold', fontsize=9)

        # RMSE comparison
        axes[1].bar(models, rmse_vals, color=colors, alpha=0.8, edgecolor='white')
        axes[1].set_title('RMSE (Lower = Better)', fontweight='bold')
        axes[1].set_ylabel('Rs.')
        for i, v in enumerate(rmse_vals):
            axes[1].text(i, v + 1, f'Rs.{v:.1f}', ha='center', fontweight='bold', fontsize=9)

        # R2 comparison
        axes[2].bar(models, r2_vals, color=colors, alpha=0.8, edgecolor='white')
        axes[2].set_title('R2 Score (Higher = Better)', fontweight='bold')
        axes[2].set_ylabel('R2')
        axes[2].set_ylim(0, 1)
        for i, v in enumerate(r2_vals):
            axes[2].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold', fontsize=9)

        plt.tight_layout()
        chart_path = os.path.join(OUTPUTS_DIR, '06_model_comparison.png')
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[SAVED] Model comparison chart: {chart_path}")

    except Exception as e:
        print(f"[WARNING] Could not generate chart: {e}")


def train_all():
    """
    Main training pipeline. Trains all models, compares them, and saves
    the best one for the Flask API to use.
    
    Pipeline steps:
    1. Load and preprocess data (merge datasets, engineer features)
    2. Split into train (80%) and test (20%) sets
    3. Train Linear Regression (baseline)
    4. Train Random Forest (ensemble + GridSearchCV)
    5. Train XGBoost (gradient boosting + GridSearchCV)
    6. Compare all models and select the best by R2 score
    7. Save the best model + metadata + sample products
    """
    print("\n" + "=" * 60)
    print("  DYNAMIC PRICING MODEL TRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Load and prepare data
    df = merge_and_engineer_features()
    X, y, feature_cols = prepare_training_data(df)

    # Step 2: Train/test split (80/20, fixed random_state for reproducibility)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n[DATA] Train set: {X_train.shape[0]} samples")
    print(f"[DATA] Test set:  {X_test.shape[0]} samples")

    # ---- Step 3: Train Linear Regression (baseline) ----
    lr_model, lr_scaler, lr_metrics = train_linear_regression(
        X_train, X_test, y_train, y_test
    )

    # ---- Step 4: Train Random Forest ----
    rf_model, rf_feature_imp, rf_metrics = train_random_forest(
        X_train, X_test, y_train, y_test
    )

    # ---- Step 5: Train XGBoost ----
    xgb_model, xgb_feature_imp, xgb_metrics = train_xgboost(
        X_train, X_test, y_train, y_test
    )

    # ---- Step 6: Compare all models ----
    all_metrics = {
        'Linear Reg.': lr_metrics,
        'Random Forest': rf_metrics,
    }
    all_models = {
        'Linear Reg.': (lr_model, lr_scaler),
        'Random Forest': (rf_model, None),
    }
    all_feature_imps = {
        'Random Forest': rf_feature_imp,
    }

    if xgb_metrics is not None:
        all_metrics['XGBoost'] = xgb_metrics
        all_models['XGBoost'] = (xgb_model, None)
        all_feature_imps['XGBoost'] = xgb_feature_imp

    # Print comparison table
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON RESULTS")
    print("=" * 70)
    header = f"  {'Metric':<10}"
    for name in all_metrics:
        header += f" {name:>18}"
    print(header)
    print(f"  {'-' * (10 + 18 * len(all_metrics))}")

    for metric_name in ['mae', 'rmse', 'r2']:
        row = f"  {metric_name.upper():<10}"
        for name in all_metrics:
            val = all_metrics[name][metric_name]
            if metric_name in ['mae', 'rmse']:
                row += f" {'Rs.' + str(val):>18}"
            else:
                row += f" {str(val):>18}"
        print(row)

    # ---- Select best model ----
    best_name = max(all_metrics, key=lambda k: all_metrics[k]['r2'])
    best_model, best_scaler = all_models[best_name]
    best_metrics = all_metrics[best_name]

    print(f"\n[BEST] Winner: {best_name} (R2 = {best_metrics['r2']:.4f})")

    # Save the best model
    save_model(best_model, best_scaler, feature_cols, best_metrics, 'best_model')

    # Save feature importances from the best tree-based model
    if best_name in all_feature_imps:
        all_feature_imps[best_name].to_csv(
            os.path.join(MODELS_DIR, 'feature_importances.csv'), index=False
        )

    # Save all individual models for reference
    save_model(lr_model, lr_scaler, feature_cols, lr_metrics, 'linear_regression')
    save_model(rf_model, None, feature_cols, rf_metrics, 'random_forest')
    if xgb_model is not None:
        save_model(xgb_model, None, feature_cols, xgb_metrics, 'xgboost')

    # Save sample products for the dashboard
    sample_products = df.head(50).to_dict(orient='records')
    sample_path = os.path.join(MODELS_DIR, 'sample_products.json')
    with open(sample_path, 'w') as f:
        json.dump(sample_products, f, indent=2, default=str)
    print(f"[SAVED] Sample products saved to: {sample_path}")

    # Generate visualization
    generate_model_comparison_chart(all_metrics)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)

    return {
        'all_metrics': all_metrics,
        'best_model': best_name,
    }


if __name__ == '__main__':
    results = train_all()
