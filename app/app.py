"""
Flask API for the Dynamic Pricing Prediction System.
Serves the seller dashboard and prediction endpoints.
"""

import os
import sys
import json

from flask import Flask, render_template, request, jsonify

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import predict_price, get_model_info, get_sample_products

app = Flask(__name__)


@app.route('/')
def dashboard():
    """Serve the seller dashboard."""
    return render_template('dashboard.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Accept product features and return optimal price prediction."""
    try:
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        total_units = float(data.get('total_units_sold', 0))
        num_orders = float(data.get('num_orders', 0))
        amazon_mrp = float(data.get('amazon_mrp', 0))
        avg_comp = float(data.get('avg_competitor_mrp', 0))
        min_comp = float(data.get('min_competitor_mrp', 0))
        max_comp = float(data.get('max_competitor_mrp', 0))
        total_stock = float(data.get('total_stock', 0))
        num_skus = float(data.get('num_skus', 1))

        input_features = {
            'total_units_sold': total_units,
            'num_orders': num_orders,
            'avg_qty_per_order': total_units / num_orders if num_orders > 0 else 1,
            'b2b_ratio': float(data.get('b2b_ratio', 0)),
            'cat_Amazon MRP': amazon_mrp,
            'cat_avg_competitor_mrp': avg_comp,
            'cat_min_competitor_mrp': min_comp,
            'cat_max_competitor_mrp': max_comp,
            'cat_mrp_spread': max_comp - min_comp,
            'cat_price_diff_vs_competitors': amazon_mrp - avg_comp,
            'cat_discount_amount': float(data.get('discount_amount', 0)),
            'cat_discount_pct': float(data.get('discount_pct', 0)),
            'cat_Weight': float(data.get('weight', 0.3)),
            'cat_total_stock': total_stock,
            'cat_avg_stock': total_stock / num_skus if num_skus > 0 else 0,
            'cat_num_skus': num_skus,
            'demand_score': min(total_units / 100, 1.0),
            'inventory_ratio': min(total_stock / total_units, 100) if total_units > 0 else 1,
            'competitiveness_index': (
                amazon_mrp / avg_comp if avg_comp > 0 else 1.0
            ),
            'orders_per_variant': num_orders / num_skus if num_skus > 0 else 0,
            'category_encoded': int(data.get('category_encoded', 0)),
            'season_encoded': int(data.get('season_encoded', 0)),
            'fulfilment_encoded': int(data.get('fulfilment_encoded', 0)),
            'size_encoded': int(data.get('size_encoded', 3)),
        }

        result = predict_price(input_features)

        return jsonify({
            'success': True,
            'predicted_price': result['predicted_price'],
            'model_type': result['model_type'],
            'model_metrics': result['model_metrics'],
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/products')
def api_products():
    """Return sample products from the dataset."""
    try:
        products = get_sample_products()
        return jsonify({'success': True, 'products': products[:20]})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/model-info')
def api_model_info():
    """Return model metrics and information."""
    try:
        info = get_model_info()
        if info:
            return jsonify({'success': True, 'model_info': info})
        else:
            return jsonify({'error': 'No model info found. Train the model first.'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\nStarting Dynamic Pricing Prediction System...")
    print("Dashboard: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
