import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from threading import Thread
from pyngrok import ngrok
from sklearn.preprocessing import StandardScaler
import re

app = Flask(__name__)
CORS(app)

# Load the dataset
df = pd.read_csv('smartphones.csv')

# Preprocessing functions
def preprocess_data():
    """Preprocess the smartphone dataset"""
    global df

    # Handle missing values
    df['ROM'] = df['ROM'].fillna(0)
    df['Launched Price (USA)'] = df['Launched Price (USA)'].fillna(df['Launched Price (USA)'].median())

    # Create feature columns for KNN
    df['price_normalized'] = df['Launched Price (USA)']
    df['ram_normalized'] = df['RAM']
    df['storage_normalized'] = df['ROM']
    df['camera_score'] = (df['Front Camera'] + df['Back Camera']) / 2
    df['battery_normalized'] = df['Battery Capacity']
    df['screen_normalized'] = df['Screen Size']

    # Extract processor tier (simplified)
    df['processor_tier'] = df['Processor'].apply(categorize_processor)

    return df

def categorize_processor(processor):
    """Categorize processor into tiers"""
    processor_str = str(processor).lower()

    # Flagship tier
    if any(x in processor_str for x in ['8 gen 3', '8 gen 2', '8 elite', 'a17', 'a16', '9000s', '9010', '9400']):
        return 4
    # High tier
    elif any(x in processor_str for x in ['8 gen 1', '8+', 'a15', 'a14', '8100', '8200', '8300', '9200']):
        return 3
    # Mid tier
    elif any(x in processor_str for x in ['7 gen', '778g', '780g', '695', '6100', '7025', '7300', 'helio g99', 'helio g96']):
        return 2
    # Entry tier
    else:
        return 1

def calculate_euclidean_distance(user_prefs, phone_features):
    """Calculate Euclidean distance between user preferences and phone features"""
    # Extract features
    features = ['price_normalized', 'ram_normalized', 'storage_normalized',
                'camera_score', 'battery_normalized', 'screen_normalized', 'processor_tier']

    user_vector = np.array([user_prefs[f] for f in features])
    phone_vector = np.array([phone_features[f] for f in features])

    # Calculate weights based on user importance
    weights = np.array([
        user_prefs.get('price_weight', 1.0),
        user_prefs.get('ram_weight', 1.0),
        user_prefs.get('storage_weight', 1.0),
        user_prefs.get('camera_weight', 1.0),
        user_prefs.get('battery_weight', 1.0),
        user_prefs.get('screen_weight', 1.0),
        user_prefs.get('processor_weight', 1.0)
    ])

    # Weighted Euclidean distance
    distance = np.sqrt(np.sum(weights * (user_vector - phone_vector) ** 2))

    return distance

def get_screen_size_range(size_pref):
    """Get screen size range based on preference"""
    if size_pref == 'compact':
        return (0, 6.0)
    elif size_pref == 'standard':
        return (6.0, 6.5)
    elif size_pref == 'large':
        return (6.5, 7.0)
    elif size_pref == 'tablet':
        return (7.0, 15.0)
    else:
        return (0, 15.0)

def map_performance_to_tier(performance):
    """Map performance level to processor tier"""
    mapping = {
        'basic': 1,
        'moderate': 2,
        'high': 3,
        'flagship': 4
    }
    return mapping.get(performance, 2)

@app.route('/api/recommendations', methods=['POST'])
def get_recommendations():
    """Main endpoint for getting smartphone recommendations"""
    try:
        data = request.json

        # Extract user preferences
        budget = data.get('budget', 1000)
        performance = data.get('performance', 'moderate')
        ram = data.get('ram', 8)
        storage = data.get('storage', 128)
        camera_importance = data.get('cameraImportance', 3)
        battery_importance = data.get('batteryImportance', 3)
        screen_size_pref = data.get('screenSize', 'any')
        brand_pref = data.get('brand', '').lower()

        # Filter dataset based on hard constraints
        filtered_df = df.copy()

        # Budget filter (allow up to 10% over budget)
        filtered_df = filtered_df[filtered_df['Launched Price (USA)'] <= budget * 1.1]

        # Screen size filter
        screen_min, screen_max = get_screen_size_range(screen_size_pref)
        filtered_df = filtered_df[(filtered_df['Screen Size'] >= screen_min) &
                                   (filtered_df['Screen Size'] <= screen_max)]

        # Brand filter
        if brand_pref and brand_pref != 'no preference':
            filtered_df = filtered_df[filtered_df['Brand'].str.lower() == brand_pref]

        # If too few results, relax constraints
        if len(filtered_df) < 5:
            filtered_df = df[df['Launched Price (USA)'] <= budget * 1.2]

        # Create user preference vector
        user_prefs = {
            'price_normalized': budget,
            'ram_normalized': ram,
            'storage_normalized': storage,
            'camera_score': (camera_importance / 5) * 100,  # Scale to 0-100
            'battery_normalized': (battery_importance / 5) * 5000,  # Scale to typical battery range
            'screen_normalized': (screen_min + screen_max) / 2,
            'processor_tier': map_performance_to_tier(performance),
            'price_weight': 2.0,  # Price is important
            'ram_weight': 1.5,
            'storage_weight': 1.0,
            'camera_weight': camera_importance / 3,
            'battery_weight': battery_importance / 3,
            'screen_weight': 1.0,
            'processor_weight': 1.5
        }

        # Calculate distances for all phones
        distances = []
        for idx, row in filtered_df.iterrows():
            phone_features = {
                'price_normalized': row['price_normalized'],
                'ram_normalized': row['ram_normalized'],
                'storage_normalized': row['storage_normalized'],
                'camera_score': row['camera_score'],
                'battery_normalized': row['battery_normalized'],
                'screen_normalized': row['screen_normalized'],
                'processor_tier': row['processor_tier']
            }

            distance = calculate_euclidean_distance(user_prefs, phone_features)
            distances.append((idx, distance))

        # Sort by distance (KNN - find K nearest neighbors)
        distances.sort(key=lambda x: x[1])

        # Get top 5 recommendations
        k = min(5, len(distances))
        top_k_indices = [idx for idx, _ in distances[:k]]

        # Prepare recommendations
        recommendations = []
        max_distance = distances[0][1] if distances else 1

        for idx in top_k_indices:
            phone = filtered_df.loc[idx]
            distance = next(d for i, d in distances if i == idx)

            # Calculate similarity score (inverse of distance, normalized to 0-100)
            similarity = max(0, 100 - (distance / max_distance * 50))

            recommendation = {
                'name': f"{phone['Brand']} {phone['Model']}",
                'brand': phone['Brand'],
                'price': float(phone['Launched Price (USA)']),
                'ram': int(phone['RAM']),
                'storage': int(phone['ROM']) if phone['ROM'] > 0 else 'N/A',
                'screenSize': f"{phone['Screen Size']}\"",
                'similarity': int(similarity),
                'distance': float(distance),
                'specs': {
                    'Processor': phone['Processor'],
                    'Display': f"{phone['Screen Size']}\" display",
                    'Front Camera': f"{phone['Front Camera']}MP",
                    'Back Camera': f"{phone['Back Camera']}MP",
                    'Battery': f"{phone['Battery Capacity']} mAh",
                    'Weight': f"{phone['Mobile Weight']}g",
                    'Year': int(phone['Launched Year'])
                },
                'features': []  # Can be enhanced based on specs
            }

            recommendations.append(recommendation)

        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'total_matches': len(filtered_df)
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/brands', methods=['GET'])
def get_brands():
    """Get list of available brands"""
    brands = sorted(df['Brand'].unique().tolist())
    return jsonify({'brands': brands})

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get dataset statistics"""
    stats = {
        'total_phones': len(df),
        'brands': len(df['Brand'].unique()),
        'price_range': {
            'min': float(df['Launched Price (USA)'].min()),
            'max': float(df['Launched Price (USA)'].max()),
            'avg': float(df['Launched Price (USA)'].mean())
        },
        'ram_range': {
            'min': int(df['RAM'].min()),
            'max': int(df['RAM'].max())
        },
        'storage_range': {
            'min': int(df['ROM'].min()),
            'max': int(df['ROM'].max())
        }
    }
    return jsonify(stats)

if __name__ == '__main__':
    # Preprocess data on startup
    preprocess_data()
    print(f"Dataset loaded: {len(df)} smartphones")
    print(f"Brands available: {df['Brand'].nunique()}")

    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)

# At the end of the file:
if __name__ == '__main__':
    # Start ngrok tunnel
    public_url = ngrok.connect(5000)
    print(' * Tunnel URL:', public_url)

    # Run Flask app
    app.run(port=5000)