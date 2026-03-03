"""
Data Preprocessing Module
Loads, cleans, merges, and engineers features from the Kaggle E-Commerce Sales Dataset.
"""

import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')


def load_amazon_sales():
    """Load and clean the Amazon Sale Report dataset."""
    filepath = os.path.join(DATA_DIR, 'Amazon Sale Report.csv')
    df = pd.read_csv(filepath, low_memory=False)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Drop unnamed columns
    unnamed_cols = [c for c in df.columns if 'Unnamed' in str(c)]
    df.drop(columns=unnamed_cols, inplace=True, errors='ignore')

    if 'index' in df.columns:
        df.drop(columns=['index'], inplace=True)

    # Parse dates
    df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')

    # Clean numeric columns
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
    df['Qty'] = pd.to_numeric(df['Qty'], errors='coerce')

    # Drop invalid rows
    df = df.dropna(subset=['Amount', 'Qty'])
    df = df[df['Qty'] > 0]
    df = df[df['Amount'] > 0]

    # Price per unit
    df['price_per_unit'] = df['Amount'] / df['Qty']

    # Time features
    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek

    season_map = {
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer',
        9: 'Fall', 10: 'Fall', 11: 'Fall'
    }
    df['season'] = df['month'].map(season_map)

    # Clean categorical columns
    df['order_status'] = df['Status'].astype(str).str.strip()
    df['fulfilment_type'] = df['Fulfilment'].astype(str).str.strip()
    df['Category'] = df['Category'].astype(str).str.strip().str.lower()
    df['Size'] = df['Size'].astype(str).str.strip().str.upper()
    df['ship_state'] = df['ship-state'].astype(str).str.strip().str.upper() if 'ship-state' in df.columns else 'UNKNOWN'

    # B2B flag
    df['is_b2b'] = df['B2B'].astype(str).str.strip().str.upper().map({'TRUE': 1, 'FALSE': 0}).fillna(0).astype(int)

    print(f"[Amazon Sales] Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"[Categories] {df['Category'].nunique()} unique: {df['Category'].value_counts().head(8).to_dict()}")
    return df


def load_pricing_data():
    """Load the May-2022 pricing data with MRPs across platforms."""
    filepath = os.path.join(DATA_DIR, 'May-2022.csv')
    df = pd.read_csv(filepath, low_memory=False)
    df.columns = df.columns.str.strip()

    if 'index' in df.columns:
        df.drop(columns=['index'], inplace=True)

    # MRP columns across platforms (competitor prices)
    mrp_cols = ['Ajio MRP', 'Amazon MRP', 'Amazon FBA MRP', 'Flipkart MRP',
                'Limeroad MRP', 'Myntra MRP', 'Paytm MRP', 'Snapdeal MRP']

    for col in mrp_cols + ['TP', 'MRP Old', 'Final MRP Old', 'Weight']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Clean Category to lowercase for matching
    df['Category'] = df['Category'].astype(str).str.strip().str.lower()

    # Calculate per-category avg competitor prices
    competitor_cols = [c for c in mrp_cols if c in df.columns and c != 'Amazon MRP']

    if competitor_cols:
        df['avg_competitor_mrp'] = df[competitor_cols].mean(axis=1)
        df['min_competitor_mrp'] = df[competitor_cols].min(axis=1)
        df['max_competitor_mrp'] = df[competitor_cols].max(axis=1)
        df['mrp_spread'] = df['max_competitor_mrp'] - df['min_competitor_mrp']

    if 'Amazon MRP' in df.columns and 'avg_competitor_mrp' in df.columns:
        df['price_diff_vs_competitors'] = df['Amazon MRP'] - df['avg_competitor_mrp']

    if 'MRP Old' in df.columns and 'Final MRP Old' in df.columns:
        df['discount_amount'] = df['MRP Old'] - df['Final MRP Old']
        df['discount_pct'] = (df['discount_amount'] / df['MRP Old'] * 100).round(2)

    # Aggregate by category for cross-file merge
    agg_cols = ['Amazon MRP', 'avg_competitor_mrp', 'min_competitor_mrp',
                'max_competitor_mrp', 'mrp_spread', 'price_diff_vs_competitors',
                'discount_amount', 'discount_pct', 'Weight', 'TP', 'MRP Old', 'Final MRP Old']
    agg_cols = [c for c in agg_cols if c in df.columns]

    category_pricing = df.groupby('Category')[agg_cols].mean().reset_index()

    # Add prefix to avoid column conflict
    for col in agg_cols:
        category_pricing.rename(columns={col: f'cat_{col}'}, inplace=True)

    print(f"[Pricing Data] Loaded {len(df)} rows -> {len(category_pricing)} category-level pricing aggregates")
    print(f"[Pricing Categories] {category_pricing['Category'].tolist()}")

    return category_pricing


def load_stock_data():
    """Load inventory/stock data from Sale Report, aggregated by category."""
    filepath = os.path.join(DATA_DIR, 'Sale Report.csv')
    df = pd.read_csv(filepath, low_memory=False)
    df.columns = df.columns.str.strip()

    if 'index' in df.columns:
        df.drop(columns=['index'], inplace=True)

    df['Stock'] = pd.to_numeric(df['Stock'], errors='coerce').fillna(0)
    df['Category'] = df['Category'].astype(str).str.strip().str.lower()

    # Aggregate stock by category
    stock_agg = df.groupby('Category').agg(
        cat_total_stock=('Stock', 'sum'),
        cat_avg_stock=('Stock', 'mean'),
        cat_num_skus=('SKU Code', 'count')
    ).reset_index()

    print(f"[Stock Data] Loaded {len(df)} rows -> {len(stock_agg)} category-level stock aggregates")
    return stock_agg


def merge_and_engineer_features():
    """
    Merge all datasets and create the final feature-engineered dataframe.
    Strategy: Use Amazon Sales as primary dataset, enrich with category-level
    pricing and stock data from the other files.
    """
    print("=" * 60)
    print("LOADING AND PREPROCESSING DATA")
    print("=" * 60)

    sales_df = load_amazon_sales()
    pricing_df = load_pricing_data()
    stock_df = load_stock_data()

    # --- Aggregate sales per SKU (for SKU-level features) ---
    sku_col = 'SKU'
    sku_agg = sales_df.groupby(sku_col).agg(
        total_units_sold=('Qty', 'sum'),
        total_revenue=('Amount', 'sum'),
        avg_price_per_unit=('price_per_unit', 'mean'),
        num_orders=('Qty', 'count'),
        avg_qty_per_order=('Qty', 'mean'),
    ).reset_index()

    # Get most common category, fulfilment, season, size, state per SKU
    for col_name, source_col in [('category', 'Category'), ('fulfilment', 'fulfilment_type'),
                                   ('primary_season', 'season'), ('primary_size', 'Size')]:
        mode_df = sales_df.groupby(sku_col)[source_col].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unknown'
        ).reset_index()
        mode_df.columns = [sku_col, col_name]
        sku_agg = sku_agg.merge(mode_df, on=sku_col, how='left')

    # B2B ratio per SKU
    b2b_df = sales_df.groupby(sku_col)['is_b2b'].mean().reset_index()
    b2b_df.columns = [sku_col, 'b2b_ratio']
    sku_agg = sku_agg.merge(b2b_df, on=sku_col, how='left')

    print(f"\n[SKU Aggregated] {len(sku_agg)} unique SKUs")

    # --- Merge with category-level pricing data ---
    merged = sku_agg.merge(pricing_df, left_on='category', right_on='Category', how='left')
    if 'Category' in merged.columns:
        merged.drop(columns=['Category'], inplace=True)

    # --- Merge with category-level stock data ---
    merged = merged.merge(stock_df, left_on='category', right_on='Category', how='left')
    if 'Category' in merged.columns:
        merged.drop(columns=['Category'], inplace=True)

    # Fill missing values from pricing/stock with 0
    fill_cols = [c for c in merged.columns if c.startswith('cat_')]
    merged[fill_cols] = merged[fill_cols].fillna(0)

    print(f"[After Category Merge] {len(merged)} rows")

    # --- Engineer additional features ---

    # Demand score (percentile rank of units sold)
    merged['demand_score'] = merged['total_units_sold'].rank(pct=True).round(4)

    # Revenue per unit
    merged['revenue_per_unit'] = np.where(
        merged['total_units_sold'] > 0,
        merged['total_revenue'] / merged['total_units_sold'],
        0
    )

    # Inventory ratio (category stock / SKU units sold)
    merged['inventory_ratio'] = np.where(
        merged['total_units_sold'] > 0,
        merged['cat_total_stock'] / merged['total_units_sold'],
        0
    )
    merged['inventory_ratio'] = merged['inventory_ratio'].clip(upper=100)

    # Price competitiveness index
    merged['competitiveness_index'] = np.where(
        merged['cat_avg_competitor_mrp'] > 0,
        merged['avg_price_per_unit'] / merged['cat_avg_competitor_mrp'],
        1
    )
    merged['competitiveness_index'] = merged['competitiveness_index'].clip(0.01, 10)

    # Orders per variant
    merged['orders_per_variant'] = np.where(
        merged['cat_num_skus'] > 0,
        merged['num_orders'] / merged['cat_num_skus'],
        0
    )

    # Category encoding
    merged['category_encoded'] = merged['category'].astype('category').cat.codes

    # Season encoding
    season_codes = {'Winter': 0, 'Spring': 1, 'Summer': 2, 'Fall': 3}
    merged['season_encoded'] = merged['primary_season'].map(season_codes).fillna(0).astype(int)

    # Fulfilment encoding
    merged['fulfilment_encoded'] = merged['fulfilment'].astype('category').cat.codes

    # Size encoding (ordinal)
    size_order = {'XS': 0, 'S': 1, 'M': 2, 'L': 3, 'XL': 4, 'XXL': 5, 'XXXL': 6, '3XL': 6, '4XL': 7, '5XL': 8, 'FREE': 3}
    merged['size_encoded'] = merged['primary_size'].map(size_order).fillna(3).astype(int)

    # Drop rows with missing target
    merged = merged.dropna(subset=['avg_price_per_unit'])

    # Remove extreme outliers
    q_low = merged['avg_price_per_unit'].quantile(0.01)
    q_high = merged['avg_price_per_unit'].quantile(0.99)
    merged = merged[(merged['avg_price_per_unit'] >= q_low) & (merged['avg_price_per_unit'] <= q_high)]

    print(f"[Final Dataset] {len(merged)} rows, {len(merged.columns)} columns")
    print(f"[Target] avg_price_per_unit range: {merged['avg_price_per_unit'].min():.2f} to {merged['avg_price_per_unit'].max():.2f}")

    return merged


def get_feature_columns():
    """Return the list of feature columns used for model training."""
    return [
        'total_units_sold',
        'num_orders',
        'avg_qty_per_order',
        'b2b_ratio',
        'cat_Amazon MRP',
        'cat_avg_competitor_mrp',
        'cat_min_competitor_mrp',
        'cat_max_competitor_mrp',
        'cat_mrp_spread',
        'cat_price_diff_vs_competitors',
        'cat_discount_amount',
        'cat_discount_pct',
        'cat_Weight',
        'cat_total_stock',
        'cat_avg_stock',
        'cat_num_skus',
        'demand_score',
        'inventory_ratio',
        'competitiveness_index',
        'orders_per_variant',
        'category_encoded',
        'season_encoded',
        'fulfilment_encoded',
        'size_encoded',
    ]


def get_target_column():
    """Return the target column name."""
    return 'avg_price_per_unit'


def prepare_training_data(df=None):
    """Prepare X (features) and y (target) for model training."""
    if df is None:
        df = merge_and_engineer_features()

    feature_cols = get_feature_columns()
    target_col = get_target_column()

    available_features = [c for c in feature_cols if c in df.columns]

    X = df[available_features].copy()
    y = df[target_col].copy()

    X = X.fillna(0)

    # Replace infinities
    X = X.replace([np.inf, -np.inf], 0)

    print(f"\n[Training Data] X shape: {X.shape}, y shape: {y.shape}")
    print(f"[Features Used] {len(available_features)}: {available_features}")

    return X, y, available_features


if __name__ == '__main__':
    df = merge_and_engineer_features()
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(df.describe().round(2))
    print("\nColumns:", list(df.columns))
