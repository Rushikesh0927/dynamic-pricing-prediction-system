"""
=============================================================================
Exploratory Data Analysis (EDA) - Dynamic Pricing Prediction System
=============================================================================
This script performs a comprehensive analysis of the E-Commerce Sales Dataset
to understand data distributions, trends, correlations, and pricing patterns
before model training.

Author: Eleti Saikiran Reddy
Dataset: Kaggle E-Commerce Sales Dataset
         (https://www.kaggle.com/datasets/thedevastator/unlock-profits-with-e-commerce-sales-data)
=============================================================================
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Windows
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ---- Setup ----
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Style configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('viridis')
FIGSIZE = (14, 8)
DPI = 150

print("=" * 70)
print("  EXPLORATORY DATA ANALYSIS - E-Commerce Sales Dataset")
print("=" * 70)


# =============================================================================
# 1. LOAD AND INSPECT DATA
# =============================================================================
print("\n[1/7] LOADING AND INSPECTING DATA...")

# Load Amazon Sale Report (main sales data)
sales_df = pd.read_csv(os.path.join(DATA_DIR, 'Amazon Sale Report.csv'), low_memory=False)
sales_df.columns = sales_df.columns.str.strip()

# Load Pricing Data (MRPs across platforms)
pricing_df = pd.read_csv(os.path.join(DATA_DIR, 'May-2022.csv'), low_memory=False)
pricing_df.columns = pricing_df.columns.str.strip()

# Load Stock Data (inventory)
stock_df = pd.read_csv(os.path.join(DATA_DIR, 'Sale Report.csv'), low_memory=False)
stock_df.columns = stock_df.columns.str.strip()

print(f"\n  Amazon Sales Report:")
print(f"    Shape: {sales_df.shape[0]:,} rows x {sales_df.shape[1]} columns")
print(f"    Columns: {list(sales_df.columns)}")
print(f"\n  Pricing Data (May 2022):")
print(f"    Shape: {pricing_df.shape[0]:,} rows x {pricing_df.shape[1]} columns")
print(f"    Columns: {list(pricing_df.columns)}")
print(f"\n  Stock/Sale Report:")
print(f"    Shape: {stock_df.shape[0]:,} rows x {stock_df.shape[1]} columns")
print(f"    Columns: {list(stock_df.columns)}")

# Data types and missing values
print("\n  --- Amazon Sales: Data Types & Missing Values ---")
for col in sales_df.columns[:15]:
    missing = sales_df[col].isnull().sum()
    pct = (missing / len(sales_df) * 100)
    print(f"    {col:25s}  dtype={str(sales_df[col].dtype):10s}  missing={missing:6d} ({pct:.1f}%)")


# =============================================================================
# 2. DATA CLEANING
# =============================================================================
print("\n[2/7] CLEANING DATA...")

# Clean Amazon Sales
sales_df['Date'] = pd.to_datetime(sales_df['Date'], format='mixed', errors='coerce')
sales_df['Amount'] = pd.to_numeric(sales_df['Amount'], errors='coerce')
sales_df['Qty'] = pd.to_numeric(sales_df['Qty'], errors='coerce')
sales_df['Category'] = sales_df['Category'].astype(str).str.strip().str.lower()
sales_df['Size'] = sales_df['Size'].astype(str).str.strip().str.upper()
sales_df['Fulfilment'] = sales_df['Fulfilment'].astype(str).str.strip()
sales_df['Status'] = sales_df['Status'].astype(str).str.strip()

# Filter valid transactions
clean_sales = sales_df.dropna(subset=['Amount', 'Qty'])
clean_sales = clean_sales[(clean_sales['Qty'] > 0) & (clean_sales['Amount'] > 0)]
clean_sales['price_per_unit'] = clean_sales['Amount'] / clean_sales['Qty']

print(f"  Original rows: {len(sales_df):,}")
print(f"  After cleaning: {len(clean_sales):,} (removed {len(sales_df) - len(clean_sales):,} invalid rows)")

# Clean Pricing
for col in ['Ajio MRP', 'Amazon MRP', 'Amazon FBA MRP', 'Flipkart MRP',
            'Limeroad MRP', 'Myntra MRP', 'Paytm MRP', 'Snapdeal MRP',
            'TP', 'MRP Old', 'Final MRP Old']:
    if col in pricing_df.columns:
        pricing_df[col] = pd.to_numeric(pricing_df[col], errors='coerce')

pricing_df['Category'] = pricing_df['Category'].astype(str).str.strip().str.lower()

# Clean Stock
stock_df['Stock'] = pd.to_numeric(stock_df['Stock'], errors='coerce').fillna(0)
stock_df['Category'] = stock_df['Category'].astype(str).str.strip().str.lower()


# =============================================================================
# 3. UNIVARIATE ANALYSIS - Distribution Plots
# =============================================================================
print("\n[3/7] GENERATING DISTRIBUTION PLOTS...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Distribution Analysis of Key Variables', fontsize=16, fontweight='bold', y=1.02)

# 3a. Price per unit distribution
ax = axes[0, 0]
price_data = clean_sales['price_per_unit'].clip(upper=clean_sales['price_per_unit'].quantile(0.99))
ax.hist(price_data, bins=50, color='#6366f1', alpha=0.7, edgecolor='white', linewidth=0.5)
ax.axvline(price_data.mean(), color='#f43f5e', linestyle='--', linewidth=2, label=f'Mean: Rs.{price_data.mean():.0f}')
ax.axvline(price_data.median(), color='#10b981', linestyle='--', linewidth=2, label=f'Median: Rs.{price_data.median():.0f}')
ax.set_title('Price Per Unit Distribution', fontweight='bold')
ax.set_xlabel('Price (Rs.)')
ax.set_ylabel('Frequency')
ax.legend(fontsize=8)

# 3b. Quantity distribution
ax = axes[0, 1]
qty_counts = clean_sales['Qty'].value_counts().sort_index().head(10)
ax.bar(qty_counts.index.astype(str), qty_counts.values, color='#a855f7', alpha=0.8, edgecolor='white')
ax.set_title('Order Quantity Distribution', fontweight='bold')
ax.set_xlabel('Quantity per Order')
ax.set_ylabel('Number of Orders')

# 3c. Category distribution
ax = axes[0, 2]
cat_counts = clean_sales['Category'].value_counts().head(8)
colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(cat_counts)))
bars = ax.barh(cat_counts.index, cat_counts.values, color=colors, edgecolor='white')
ax.set_title('Sales by Category', fontweight='bold')
ax.set_xlabel('Number of Transactions')
ax.invert_yaxis()
for bar, val in zip(bars, cat_counts.values):
    ax.text(val + 200, bar.get_y() + bar.get_height()/2, f'{val:,}', va='center', fontsize=8)

# 3d. Order status distribution
ax = axes[1, 0]
status_counts = clean_sales['Status'].value_counts().head(6)
ax.pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%',
       colors=plt.cm.Set3(np.linspace(0, 1, len(status_counts))),
       textprops={'fontsize': 8}, pctdistance=0.85)
ax.set_title('Order Status Distribution', fontweight='bold')

# 3e. Size distribution
ax = axes[1, 1]
size_order = ['XS', 'S', 'M', 'L', 'XL', 'XXL', 'XXXL', '3XL', '4XL', '5XL', 'FREE']
size_data = clean_sales['Size'].value_counts()
valid_sizes = [s for s in size_order if s in size_data.index]
size_vals = [size_data[s] for s in valid_sizes]
ax.bar(valid_sizes, size_vals, color='#06b6d4', alpha=0.8, edgecolor='white')
ax.set_title('Sales by Size', fontweight='bold')
ax.set_xlabel('Size')
ax.set_ylabel('Number of Transactions')
ax.tick_params(axis='x', rotation=45)

# 3f. Fulfilment method distribution
ax = axes[1, 2]
ful_counts = clean_sales['Fulfilment'].value_counts()
ax.bar(ful_counts.index, ful_counts.values, color=['#6366f1', '#f59e0b'], alpha=0.8, edgecolor='white')
ax.set_title('Fulfilment Method Distribution', fontweight='bold')
ax.set_xlabel('Fulfilment')
ax.set_ylabel('Number of Transactions')
for i, v in enumerate(ful_counts.values):
    ax.text(i, v + 500, f'{v:,}', ha='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '01_distribution_analysis.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("  Saved: 01_distribution_analysis.png")


# =============================================================================
# 4. TIME SERIES ANALYSIS - Sales Trends
# =============================================================================
print("\n[4/7] GENERATING SALES TREND ANALYSIS...")

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Sales Trend Analysis Over Time', fontsize=16, fontweight='bold', y=1.02)

# Add month column
clean_sales['month'] = clean_sales['Date'].dt.month
clean_sales['month_name'] = clean_sales['Date'].dt.strftime('%b')

# 4a. Monthly sales revenue
ax = axes[0, 0]
monthly_revenue = clean_sales.groupby('month')['Amount'].sum().sort_index()
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
valid_months = [months[m-1] for m in monthly_revenue.index if m <= 12]
ax.plot(valid_months, monthly_revenue.values, marker='o', color='#6366f1', linewidth=2.5, markersize=8)
ax.fill_between(range(len(valid_months)), monthly_revenue.values, alpha=0.15, color='#6366f1')
ax.set_title('Monthly Revenue Trend', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Total Revenue (Rs.)')
ax.tick_params(axis='x', rotation=45)

# 4b. Monthly order volume
ax = axes[0, 1]
monthly_orders = clean_sales.groupby('month')['Qty'].sum().sort_index()
ax.bar(valid_months, monthly_orders.values, color='#a855f7', alpha=0.8, edgecolor='white')
ax.set_title('Monthly Units Sold', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Total Units Sold')
ax.tick_params(axis='x', rotation=45)

# 4c. Average price per unit by month
ax = axes[1, 0]
monthly_avg_price = clean_sales.groupby('month')['price_per_unit'].mean().sort_index()
ax.plot(valid_months, monthly_avg_price.values, marker='s', color='#10b981', linewidth=2.5, markersize=8)
ax.fill_between(range(len(valid_months)), monthly_avg_price.values, alpha=0.15, color='#10b981')
ax.set_title('Avg Price Per Unit by Month', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Avg Price (Rs.)')
ax.tick_params(axis='x', rotation=45)

# 4d. Category-wise monthly revenue
ax = axes[1, 1]
top_cats = clean_sales['Category'].value_counts().head(4).index
cat_monthly = clean_sales[clean_sales['Category'].isin(top_cats)].groupby(
    ['month', 'Category'])['Amount'].sum().unstack(fill_value=0)
cat_colors = ['#6366f1', '#a855f7', '#06b6d4', '#f59e0b']
for i, cat in enumerate(top_cats):
    if cat in cat_monthly.columns:
        ax.plot(cat_monthly.index, cat_monthly[cat], marker='o', linewidth=2,
                label=cat.title(), color=cat_colors[i], markersize=5)
ax.set_title('Revenue Trends by Top Categories', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Revenue (Rs.)')
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '02_sales_trends.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("  Saved: 02_sales_trends.png")


# =============================================================================
# 5. MULTI-PLATFORM PRICING COMPARISON
# =============================================================================
print("\n[5/7] GENERATING PRICING COMPARISON ANALYSIS...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Multi-Platform Pricing Comparison', fontsize=16, fontweight='bold', y=1.02)

mrp_cols = ['Ajio MRP', 'Amazon MRP', 'Amazon FBA MRP', 'Flipkart MRP',
            'Limeroad MRP', 'Myntra MRP', 'Paytm MRP', 'Snapdeal MRP']
mrp_cols = [c for c in mrp_cols if c in pricing_df.columns]

# 5a. Box plot of MRPs across platforms
ax = axes[0]
mrp_data = pricing_df[mrp_cols].dropna()
bp = ax.boxplot([mrp_data[col].dropna() for col in mrp_cols],
                labels=[c.replace(' MRP', '') for c in mrp_cols],
                patch_artist=True, showfliers=False)
colors_box = plt.cm.viridis(np.linspace(0.2, 0.8, len(mrp_cols)))
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title('MRP Distribution Across Platforms', fontweight='bold')
ax.set_ylabel('MRP (Rs.)')
ax.tick_params(axis='x', rotation=45)

# 5b. Average MRP by platform
ax = axes[1]
avg_mrps = pricing_df[mrp_cols].mean().sort_values()
platform_names = [c.replace(' MRP', '') for c in avg_mrps.index]
bars = ax.barh(platform_names, avg_mrps.values,
               color=plt.cm.viridis(np.linspace(0.2, 0.8, len(avg_mrps))),
               edgecolor='white')
ax.set_title('Average MRP by Platform', fontweight='bold')
ax.set_xlabel('Average MRP (Rs.)')
for bar, val in zip(bars, avg_mrps.values):
    ax.text(val + 10, bar.get_y() + bar.get_height()/2, f'Rs.{val:.0f}', va='center', fontsize=9)

# 5c. Price correlation heatmap across platforms
ax = axes[2]
corr = pricing_df[mrp_cols].corr()
short_names = [c.replace(' MRP', '').replace('Amazon FBA', 'Amz FBA') for c in corr.columns]
sns.heatmap(corr, annot=True, fmt='.2f', cmap='viridis', ax=ax,
            xticklabels=short_names, yticklabels=short_names,
            vmin=0.9, vmax=1.0, square=True)
ax.set_title('Platform Price Correlation', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '03_pricing_comparison.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("  Saved: 03_pricing_comparison.png")


# =============================================================================
# 6. FEATURE CORRELATION ANALYSIS
# =============================================================================
print("\n[6/7] GENERATING FEATURE CORRELATION ANALYSIS...")

# Build feature-engineered dataset for correlation
sys.path.insert(0, BASE_DIR)
from src.data_preprocessing import merge_and_engineer_features, get_feature_columns

df = merge_and_engineer_features()
feature_cols = get_feature_columns()
available = [c for c in feature_cols if c in df.columns] + ['avg_price_per_unit']

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.suptitle('Feature Correlation Analysis', fontsize=16, fontweight='bold', y=1.02)

# 6a. Full correlation heatmap
ax = axes[0]
corr_matrix = df[available].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
short_labels = [c.replace('cat_', '').replace('_', ' ')[:15] for c in available]
sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='RdBu_r', center=0,
            xticklabels=short_labels, yticklabels=short_labels,
            ax=ax, square=True, linewidths=0.5)
ax.set_title('Feature Correlation Heatmap', fontweight='bold')
ax.tick_params(axis='both', labelsize=7, rotation=45)

# 6b. Top correlations with target variable
ax = axes[1]
target_corr = corr_matrix['avg_price_per_unit'].drop('avg_price_per_unit').sort_values()
colors_corr = ['#f43f5e' if v < 0 else '#10b981' for v in target_corr.values]
short_feat = [c.replace('cat_', '').replace('_', ' ')[:20] for c in target_corr.index]
ax.barh(short_feat, target_corr.values, color=colors_corr, alpha=0.8, edgecolor='white')
ax.axvline(x=0, color='gray', linewidth=0.8)
ax.set_title('Feature Correlation with Target (Price)', fontweight='bold')
ax.set_xlabel('Pearson Correlation Coefficient')
ax.tick_params(axis='y', labelsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '04_feature_correlations.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("  Saved: 04_feature_correlations.png")


# =============================================================================
# 7. CATEGORY-WISE PRICE ANALYSIS
# =============================================================================
print("\n[7/7] GENERATING CATEGORY-WISE PRICE ANALYSIS...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Category-Wise Price & Demand Analysis', fontsize=16, fontweight='bold', y=1.02)

# 7a. Box plot: Price per unit by category
ax = axes[0]
top_cats = clean_sales['Category'].value_counts().head(7).index
cat_price_data = clean_sales[clean_sales['Category'].isin(top_cats)]
cat_price_clipped = cat_price_data.copy()
cat_price_clipped['price_per_unit'] = cat_price_clipped['price_per_unit'].clip(
    upper=cat_price_clipped['price_per_unit'].quantile(0.95))
cat_groups = [group['price_per_unit'].values for name, group in cat_price_clipped.groupby('Category') if name in top_cats]
cat_labels = [name.title() for name in top_cats]
bp = ax.boxplot(cat_groups, labels=cat_labels, patch_artist=True, showfliers=False)
cat_colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(cat_groups)))
for patch, color in zip(bp['boxes'], cat_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title('Price Distribution by Category', fontweight='bold')
ax.set_ylabel('Price Per Unit (Rs.)')
ax.tick_params(axis='x', rotation=45)

# 7b. Scatter: Price vs Quantity by category
ax = axes[1]
for i, cat in enumerate(top_cats[:5]):
    cat_data = clean_sales[clean_sales['Category'] == cat].sample(min(200, len(clean_sales[clean_sales['Category'] == cat])))
    ax.scatter(cat_data['price_per_unit'], cat_data['Qty'],
               alpha=0.4, s=20, label=cat.title(), color=cat_colors[i])
ax.set_title('Price vs Quantity Sold', fontweight='bold')
ax.set_xlabel('Price Per Unit (Rs.)')
ax.set_ylabel('Quantity')
ax.legend(fontsize=8)
ax.set_xlim(0, clean_sales['price_per_unit'].quantile(0.95))

# 7c. Average revenue by category
ax = axes[2]
cat_revenue = clean_sales.groupby('Category')['Amount'].mean().sort_values().tail(7)
bars = ax.barh([c.title() for c in cat_revenue.index], cat_revenue.values,
               color=plt.cm.viridis(np.linspace(0.2, 0.8, len(cat_revenue))),
               edgecolor='white')
ax.set_title('Avg Transaction Value by Category', fontweight='bold')
ax.set_xlabel('Avg Amount (Rs.)')
for bar, val in zip(bars, cat_revenue.values):
    ax.text(val + 5, bar.get_y() + bar.get_height()/2, f'Rs.{val:.0f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '05_category_analysis.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("  Saved: 05_category_analysis.png")


# =============================================================================
# SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 70)
print("  SUMMARY STATISTICS")
print("=" * 70)

print(f"""
  Dataset Summary:
  ----------------
  Total Transactions:     {len(clean_sales):,}
  Unique SKUs:            {clean_sales['SKU'].nunique():,}
  Product Categories:     {clean_sales['Category'].nunique()}
  Date Range:             {clean_sales['Date'].min()} to {clean_sales['Date'].max()}
  
  Pricing Summary:
  ----------------
  Mean Price Per Unit:     Rs.{clean_sales['price_per_unit'].mean():.2f}
  Median Price Per Unit:   Rs.{clean_sales['price_per_unit'].median():.2f}
  Min Price:               Rs.{clean_sales['price_per_unit'].min():.2f}
  Max Price:               Rs.{clean_sales['price_per_unit'].max():.2f}
  Std Deviation:           Rs.{clean_sales['price_per_unit'].std():.2f}
  
  Top Categories by Volume:
  -------------------------""")
for cat, count in clean_sales['Category'].value_counts().head(5).items():
    pct = count / len(clean_sales) * 100
    print(f"    {cat.title():20s} {count:>8,} orders ({pct:.1f}%)")

print(f"""
  Fulfilment Split:
  -----------------""")
for ful, count in clean_sales['Fulfilment'].value_counts().items():
    pct = count / len(clean_sales) * 100
    print(f"    {ful:20s} {count:>8,} orders ({pct:.1f}%)")

print(f"""
  Multi-Platform Pricing (from May-2022 catalog):
  ------------------------------------------------
  Categories covered:     {pricing_df['Category'].nunique()}
  Unique SKUs:            {pricing_df['Sku'].nunique() if 'Sku' in pricing_df.columns else 'N/A'}
  Avg Amazon MRP:         Rs.{pricing_df['Amazon MRP'].mean():.2f}
  Avg Flipkart MRP:       Rs.{pricing_df['Flipkart MRP'].mean():.2f}
  Avg Myntra MRP:         Rs.{pricing_df['Myntra MRP'].mean():.2f}
  
  Inventory (from Sale Report):
  -----------------------------
  Total SKUs in stock:    {len(stock_df):,}
  Total stock units:      {stock_df['Stock'].sum():,.0f}
  Avg stock per SKU:      {stock_df['Stock'].mean():.1f}
""")

print("=" * 70)
print("  EDA COMPLETE! All visualizations saved to outputs/ directory")
print("=" * 70)
print(f"\n  Generated files:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    if f.endswith('.png'):
        print(f"    - outputs/{f}")
