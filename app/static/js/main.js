/**
 * Dynamic Pricing Prediction System - Dashboard JavaScript
 * Handles form submission, API calls, and UI interactions.
 */

document.addEventListener('DOMContentLoaded', () => {
    loadModelInfo();
    loadProducts();
    setupForm();
    createParticles();
});

// --- Model Info ---

function loadModelInfo() {
    fetch('/api/model-info')
        .then(res => res.json())
        .then(data => {
            if (data.success && data.model_info) {
                const info = data.model_info;
                const metrics = info.metrics || {};

                updateMetric('metricR2', metrics.r2, val => val.toFixed(4));
                updateMetric('metricMAE', metrics.mae, val => 'Rs.' + val.toFixed(2));
                updateMetric('metricRMSE', metrics.rmse, val => 'Rs.' + val.toFixed(2));

                const modelType = info.model_type || 'Unknown';
                document.getElementById('metricType').textContent = modelType.replace('Regressor', '').trim();

                if (metrics.r2 !== undefined) {
                    const barWidth = Math.min(metrics.r2 * 100, 100);
                    setTimeout(() => {
                        document.getElementById('r2Bar').style.width = barWidth + '%';
                    }, 300);
                }

                const statusBadge = document.getElementById('modelStatus');
                statusBadge.innerHTML = '<span class="status-dot"></span><span>Model Ready</span>';
                statusBadge.classList.remove('error');
            } else {
                setModelError(data.error || 'Model not loaded');
            }
        })
        .catch(err => {
            setModelError('Cannot connect to server');
            console.error('Model info error:', err);
        });
}

function updateMetric(elementId, value, formatter) {
    const el = document.getElementById(elementId);
    if (value !== undefined && value !== null) {
        const formatted = formatter(value);
        animateValue(el, formatted);
    }
}

function animateValue(element, targetText) {
    element.style.opacity = '0';
    element.style.transform = 'translateY(10px)';
    setTimeout(() => {
        element.textContent = targetText;
        element.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
        element.style.opacity = '1';
        element.style.transform = 'translateY(0)';
    }, 200);
}

function setModelError(message) {
    const statusBadge = document.getElementById('modelStatus');
    statusBadge.innerHTML = '<span class="status-dot"></span><span>' + message + '</span>';
    statusBadge.classList.add('error');
}

// --- Products ---

function loadProducts() {
    const list = document.getElementById('productsList');

    fetch('/api/products')
        .then(res => res.json())
        .then(data => {
            if (data.success && data.products.length > 0) {
                list.innerHTML = '';
                data.products.forEach((product, index) => {
                    const item = document.createElement('div');
                    item.className = 'product-item';
                    item.style.animationDelay = (index * 0.05) + 's';

                    const sku = product.SKU || product.sku_base || 'N/A';
                    const cat = product.category || 'Unknown';
                    const price = product.avg_price_per_unit || 0;

                    item.innerHTML =
                        '<div class="product-info">' +
                        '<span class="product-sku">' + sku + '</span>' +
                        '<span class="product-category">' + cat + '</span>' +
                        '</div>' +
                        '<span class="product-price">Rs.' + price.toFixed(2) + '</span>';

                    item.addEventListener('click', () => fillFormFromProduct(product));
                    list.appendChild(item);
                });
            } else {
                list.innerHTML = '<div class="loading-indicator">No products available. Train the model first.</div>';
            }
        })
        .catch(err => {
            list.innerHTML = '<div class="loading-indicator">Failed to load products</div>';
            console.error('Products error:', err);
        });
}

function fillFormFromProduct(product) {
    const fields = {
        'amazonMRP': product['cat_Amazon MRP'],
        'avgCompetitor': product['cat_avg_competitor_mrp'],
        'minCompetitor': product['cat_min_competitor_mrp'],
        'maxCompetitor': product['cat_max_competitor_mrp'],
        'discountAmt': product['cat_discount_amount'],
        'discountPct': product['cat_discount_pct'],
        'weight': product['cat_Weight'],
        'unitsSold': product['total_units_sold'],
        'numOrders': product['num_orders'],
        'totalStock': product['cat_total_stock'],
        'numSkus': product['cat_num_skus'],
        'b2bRatio': product['b2b_ratio'],
    };

    for (const [id, value] of Object.entries(fields)) {
        const el = document.getElementById(id);
        if (el && value !== undefined && value !== null) {
            el.value = typeof value === 'number' ? parseFloat(value.toFixed(2)) : value;
            el.style.borderColor = 'var(--accent-indigo)';
            setTimeout(() => { el.style.borderColor = ''; }, 800);
        }
    }

    if (product.category_encoded !== undefined) {
        document.getElementById('category').value = product.category_encoded;
    }
    if (product.season_encoded !== undefined) {
        document.getElementById('season').value = product.season_encoded;
    }
    if (product.fulfilment_encoded !== undefined) {
        document.getElementById('fulfilment').value = product.fulfilment_encoded;
    }
    if (product.size_encoded !== undefined) {
        document.getElementById('size').value = product.size_encoded;
    }

    showToast('Product data loaded! Click "Get Optimal Price" to predict.', 'success');
}

// --- Prediction Form ---

function setupForm() {
    const form = document.getElementById('predictionForm');
    const btn = document.getElementById('predictBtn');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        btn.classList.add('loading');

        try {
            const formData = new FormData(form);
            const data = {};
            for (const [key, value] of formData.entries()) {
                data[key] = parseFloat(value) || 0;
            }

            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data),
            });

            const result = await response.json();

            if (result.success) {
                showResult(result);
                showToast('Price prediction generated successfully!', 'success');
            } else {
                showToast('Error: ' + (result.error || 'Unknown error'), 'error');
            }
        } catch (err) {
            showToast('Failed to connect to the server', 'error');
            console.error('Prediction error:', err);
        } finally {
            btn.classList.remove('loading');
        }
    });

    document.getElementById('refreshProducts').addEventListener('click', () => {
        loadProducts();
    });
}

function showResult(result) {
    const placeholder = document.getElementById('resultPlaceholder');
    const content = document.getElementById('resultContent');
    const priceEl = document.getElementById('resultPrice');
    const detailsEl = document.getElementById('resultDetails');

    placeholder.style.display = 'none';
    content.style.display = 'block';

    const targetPrice = result.predicted_price;
    animatePrice(priceEl, targetPrice);

    const metrics = result.model_metrics || {};
    detailsEl.innerHTML =
        '<div class="result-detail-item">' +
        '<span class="result-detail-label">Model</span>' +
        '<span class="result-detail-value">' + (result.model_type || 'N/A').replace('Regressor', '') + '</span>' +
        '</div>' +
        '<div class="result-detail-item">' +
        '<span class="result-detail-label">R2 Score</span>' +
        '<span class="result-detail-value">' + (metrics.r2 !== undefined ? metrics.r2.toFixed(4) : 'N/A') + '</span>' +
        '</div>' +
        '<div class="result-detail-item">' +
        '<span class="result-detail-label">MAE</span>' +
        '<span class="result-detail-value">' + (metrics.mae !== undefined ? 'Rs.' + metrics.mae.toFixed(2) : 'N/A') + '</span>' +
        '</div>' +
        '<div class="result-detail-item">' +
        '<span class="result-detail-label">Confidence</span>' +
        '<span class="result-detail-value">' + (metrics.r2 !== undefined ? (metrics.r2 * 100).toFixed(1) + '%' : 'N/A') + '</span>' +
        '</div>';
}

function animatePrice(element, targetPrice) {
    const duration = 1000;
    const start = performance.now();

    function step(currentTime) {
        const elapsed = currentTime - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const currentValue = targetPrice * eased;
        element.textContent = currentValue.toFixed(2);
        if (progress < 1) requestAnimationFrame(step);
    }

    requestAnimationFrame(step);
}

// --- Toast ---

function showToast(message, type) {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = 'toast ' + (type || 'success');
    toast.textContent = message;
    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateY(20px)';
        toast.style.transition = 'all 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// --- Background Particles ---

function createParticles() {
    const container = document.getElementById('bgParticles');
    for (let i = 0; i < 15; i++) {
        const particle = document.createElement('div');
        const size = Math.random() * 4 + 2;
        particle.style.cssText =
            'position:absolute;width:' + size + 'px;height:' + size + 'px;' +
            'background:rgba(99,102,241,' + (Math.random() * 0.15 + 0.05) + ');' +
            'border-radius:50%;left:' + (Math.random() * 100) + '%;top:' + (Math.random() * 100) + '%;' +
            'animation:particleFloat ' + (Math.random() * 10 + 15) + 's ease-in-out ' + (Math.random() * 8) + 's infinite alternate;';
        container.appendChild(particle);
    }

    const style = document.createElement('style');
    style.textContent = '@keyframes particleFloat{0%{transform:translate(0,0)scale(1);opacity:.3}50%{transform:translate(30px,-20px)scale(1.5);opacity:.6}100%{transform:translate(-20px,10px)scale(.8);opacity:.2}}';
    document.head.appendChild(style);
}
