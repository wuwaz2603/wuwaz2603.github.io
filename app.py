from flask import send_from_directory
from flask import send_from_directory
import os
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.preprocessing import MinMaxScaler

app = Flask(__name__)
CORS(app)

# Load the dataset
df = pd.read_csv('smartphones.csv')

# Global scalers
feature_scalers = {}

# Route to serve images from the phone_images folder
@app.route('/phone_images/<path:filename>')
def serve_phone_image(filename):
    return send_from_directory('phone_images', filename)

# Serve the HTML file
@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('.', 'smartphone.html')

def preprocess_data():
    """Preprocess the smartphone dataset with proper normalization"""
    global df, feature_scalers
    
    # Handle missing values
    df['ROM'] = df['ROM'].fillna(0)
    df['Launched Price (USA)'] = df['Launched Price (USA)'].fillna(df['Launched Price (USA)'].median())
    df['Front Camera'] = df['Front Camera'].fillna(df['Front Camera'].median())
    df['Back Camera'] = df['Back Camera'].fillna(df['Back Camera'].median())
    df['Battery Capacity'] = df['Battery Capacity'].fillna(df['Battery Capacity'].median())
    df['Screen Size'] = df['Screen Size'].fillna(df['Screen Size'].median())
    
    # Create raw feature columns
    df['price_raw'] = df['Launched Price (USA)']
    df['ram_raw'] = df['RAM']
    df['storage_raw'] = df['ROM']
    df['camera_score_raw'] = (df['Front Camera'] + df['Back Camera']) / 2
    df['battery_raw'] = df['Battery Capacity']
    df['screen_raw'] = df['Screen Size']
    df['processor_tier'] = df['Processor'].apply(categorize_processor)
    
    # Normalize features using MinMaxScaler (0-1 range)
    features_to_scale = {
        'price_raw': 'price_normalized',
        'ram_raw': 'ram_normalized',
        'storage_raw': 'storage_normalized',
        'camera_score_raw': 'camera_normalized',
        'battery_raw': 'battery_normalized',
        'screen_raw': 'screen_normalized'
    }
    
    for raw_col, norm_col in features_to_scale.items():
        scaler = MinMaxScaler()
        df[norm_col] = scaler.fit_transform(df[[raw_col]])
        feature_scalers[raw_col] = scaler
    
    # Processor tier is already 1-4, normalize to 0-1
    df['processor_normalized'] = (df['processor_tier'] - 1) / 3
    
    return df

def categorize_processor(processor):
    """Categorize processor into tiers (1-4)"""
    processor_str = str(processor).lower()
    
    # Flagship tier (4)
    if any(x in processor_str for x in ['8 gen 3', '8 gen 2', '8 elite', 'a17', 'a16', '9000s', '9010', '9400', 'a18']):
        return 4
    # High tier (3)
    elif any(x in processor_str for x in ['8 gen 1', '8+', 'a15', 'a14', '8100', '8200', '8300', '9200', 'dimensity 9']):
        return 3
    # Mid tier (2)
    elif any(x in processor_str for x in ['7 gen', '778g', '780g', '695', '6100', '7025', '7300', 'helio g99', 'helio g96', 'dimensity 7', 'dimensity 8']):
        return 2
    # Entry tier (1)
    else:
        return 1

def normalize_user_preference(value, raw_col):
    """Normalize user preference using the same scaler as dataset"""
    if raw_col in feature_scalers:
        scaler = feature_scalers[raw_col]
        return scaler.transform([[value]])[0][0]
    return value

def map_performance_to_tier(performance):
    """Map performance level to processor tier"""
    mapping = {
        'basic': 1,
        'moderate': 2,
        'high': 3,
        'flagship': 4
    }
    return mapping.get(performance, 2)

def get_screen_size_preference(size_pref):
    """Get screen size preference value"""
    mapping = {
        'compact': 5.5,
        'standard': 6.3,
        'large': 6.7,
        'tablet': 7.5,
        'any': df['Screen Size'].median()
    }
    return mapping.get(size_pref, df['Screen Size'].median())

def calculate_weighted_euclidean_distance(user_prefs, phone_features, weights):
    """Calculate weighted Euclidean distance"""
    features = ['price_normalized', 'ram_normalized', 'storage_normalized', 
                'camera_normalized', 'battery_normalized', 'screen_normalized', 
                'processor_normalized']
    
    user_vector = np.array([user_prefs[f] for f in features])
    phone_vector = np.array([phone_features[f] for f in features])
    weights_vector = np.array([weights[f] for f in features])
    
    # Weighted Euclidean distance
    distance = np.sqrt(np.sum(weights_vector * (user_vector - phone_vector) ** 2))
    
    return distance

@app.route('/api/recommendations', methods=['POST'])
def get_recommendations():
    """Main endpoint for getting smartphone recommendations - BRAND EXCLUSIVE"""
    try:
        data = request.json or {}

        # Extract user preferences
        budget = int(data.get('budget', 1000))
        performance = str(data.get('performance', 'moderate'))
        ram = int(data.get('ram', 8))
        storage = int(data.get('storage', 128))
        camera_importance = int(data.get('cameraImportance', 3))
        battery_importance = int(data.get('batteryImportance', 3))
        screen_size_pref = str(data.get('screenSize', 'any'))
        brand_pref = str(data.get('brand', '')).strip().lower()

        # === CRITICAL: STRICT BRAND FILTERING ===
        # If user selects a brand, ONLY show that brand. NO OTHER BRANDS.
        if brand_pref and brand_pref != 'no preference' and brand_pref != '':
            filtered_df = df[df['Brand'].str.strip().str.lower() == brand_pref].copy()
            
            # If no phones from this brand exist at all
            if filtered_df.empty:
                return jsonify({
                    'success': True,
                    'recommendations': [],
                    'total_matches': 0,
                    'message': f'No phones found from brand: {brand_pref.title()}'
                })
            
            print(f"Brand filter: {brand_pref} -> Found {len(filtered_df)} phones from this brand only")
        else:
            # No brand preference - show all brands
            filtered_df = df.copy()
            print(f"No brand preference - considering all {len(filtered_df)} phones")

        # Apply very soft constraints (only to avoid extreme mismatches)
        # Still ONLY from the selected brand
        max_budget_for_consideration = budget * 2.0  # Very generous budget range
        filtered_df = filtered_df[filtered_df['Launched Price (USA)'] <= max_budget_for_consideration]
        
        # Screen size soft filter (only exclude extreme mismatches)
        if screen_size_pref == 'compact':
            filtered_df = filtered_df[filtered_df['Screen Size'] <= 7.0]
        elif screen_size_pref == 'standard':
            filtered_df = filtered_df[filtered_df['Screen Size'] <= 7.5]
        elif screen_size_pref == 'large':
            filtered_df = filtered_df[filtered_df['Screen Size'] >= 5.0]
        elif screen_size_pref == 'tablet':
            filtered_df = filtered_df[filtered_df['Screen Size'] >= 6.0]

        if filtered_df.empty:
            brand_msg = f" from {brand_pref.title()}" if brand_pref and brand_pref != 'no preference' else ""
            return jsonify({
                'success': True,
                'recommendations': [],
                'total_matches': 0,
                'message': f'No phones found{brand_msg} matching your criteria. Try adjusting your preferences.'
            })

        # === Create normalized user preference vector ===
        screen_pref_value = get_screen_size_preference(screen_size_pref)
        processor_tier_pref = map_performance_to_tier(performance)
        
        user_prefs = {
            'price_normalized': normalize_user_preference(budget, 'price_raw'),
            'ram_normalized': normalize_user_preference(ram, 'ram_raw'),
            'storage_normalized': normalize_user_preference(storage, 'storage_raw'),
            'camera_normalized': normalize_user_preference(
                camera_importance * 20,  # Scale 1-5 to 20-100 MP range
                'camera_score_raw'
            ),
            'battery_normalized': normalize_user_preference(
                battery_importance * 1000,  # Scale 1-5 to 1000-5000 mAh range
                'battery_raw'
            ),
            'screen_normalized': normalize_user_preference(screen_pref_value, 'screen_raw'),
            'processor_normalized': (processor_tier_pref - 1) / 3
        }
        
        # === Define feature weights based on user importance ===
        weights = {
            'price_normalized': 3.0,  # Price is critical
            'ram_normalized': 2.0,    # RAM is important
            'storage_normalized': 1.5,  # Storage matters
            'camera_normalized': camera_importance / 2.5,  # User-defined importance
            'battery_normalized': battery_importance / 2.5,  # User-defined importance
            'screen_normalized': 2.0,  # Screen size matters
            'processor_normalized': 2.5  # Performance is important
        }

        # === Calculate KNN distances for ONLY the filtered brand ===
        distances = []
        for idx, row in filtered_df.iterrows():
            phone_features = {
                'price_normalized': float(row['price_normalized']),
                'ram_normalized': float(row['ram_normalized']),
                'storage_normalized': float(row['storage_normalized']),
                'camera_normalized': float(row['camera_normalized']),
                'battery_normalized': float(row['battery_normalized']),
                'screen_normalized': float(row['screen_normalized']),
                'processor_normalized': float(row['processor_normalized'])
            }
            
            distance = calculate_weighted_euclidean_distance(user_prefs, phone_features, weights)
            distances.append((idx, distance))

        if not distances:
            return jsonify({'success': True, 'recommendations': [], 'total_matches': 0})

        # Sort by distance (nearest neighbors first)
        distances.sort(key=lambda x: x[1])
        
        # Get top K recommendations (or all if less than K available)
        # Show ALL phones from the selected brand, up to 10
        k = min(10, len(distances))
        top_k_indices = [i for i, _ in distances[:k]]
        
        # Calculate similarity scores (0-100%)
        max_distance = distances[-1][1] if len(distances) > 1 else distances[0][1]
        if max_distance == 0:
            max_distance = 1.0

        # === Prepare final recommendations (ONLY from selected brand) ===
        recommendations = []
        for idx in top_k_indices:
            phone = filtered_df.loc[idx]
            distance = next(d for i, d in distances if i == idx)
            
            # Calculate similarity: inverse of normalized distance
            similarity = max(0, min(100, 100 * (1 - distance / max_distance)))
            
            # Additional penalty if phone exceeds budget (but still show it)
            if phone['Launched Price (USA)'] > budget:
                overage_penalty = min(20, (phone['Launched Price (USA)'] - budget) / budget * 30)
                similarity -= overage_penalty
            
            rec = {
                'name': f"{phone['Brand']} {phone['Model']}",
                'brand': str(phone['Brand']),
                'price': float(phone['Launched Price (USA)']),
                'ram': int(phone['RAM']),
                'storage': int(phone['ROM']) if float(phone['ROM']) > 0 else 0,
                'screenSize': f"{phone['Screen Size']:.1f}\"",
                'similarity': max(0, int(similarity)),
                'distance': float(distance),
                'specs': {
                    'Processor': str(phone['Processor']),
                    'Processor Tier': f"Tier {int(phone['processor_tier'])} ({['Entry', 'Mid', 'High', 'Flagship'][int(phone['processor_tier'])-1]})",
                    'Display': f"{phone['Screen Size']:.1f}\" display",
                    'Front Camera': f"{int(phone['Front Camera'])}MP" if not np.isnan(phone['Front Camera']) else 'N/A',
                    'Back Camera': f"{int(phone['Back Camera'])}MP" if not np.isnan(phone['Back Camera']) else 'N/A',
                    'Battery': f"{int(phone['Battery Capacity'])} mAh" if not np.isnan(phone['Battery Capacity']) else 'N/A',
                    'Weight': f"{int(phone['Mobile Weight'])}g" if not np.isnan(phone['Mobile Weight']) else 'N/A',
                    'Year': int(phone['Launched Year']) if not np.isnan(phone['Launched Year']) else 'N/A'
                },
                'match_details': {
                    'price_match': 'Within budget' if phone['Launched Price (USA)'] <= budget else f'${int(phone["Launched Price (USA)"] - budget)} over budget',
                    'ram_match': 'Meets requirement' if phone['RAM'] >= ram else f'{ram - phone["RAM"]}GB below requirement',
                    'storage_match': 'Meets requirement' if phone['ROM'] >= storage else f'{storage - phone["ROM"]}GB below requirement'
                }
            }
            recommendations.append(rec)
        
        # Sort final recommendations by similarity score
        recommendations.sort(key=lambda x: x['similarity'], reverse=True)
        
        # Show top 5 (or less if brand has fewer phones)
        recommendations = recommendations[:5]

        brand_msg = f" from {brand_pref.title()}" if brand_pref and brand_pref != 'no preference' else ""
        
        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'total_matches': int(len(filtered_df)),
            'message': f'Showing {len(recommendations)} phone(s){brand_msg}'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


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
    preprocess_data()
    print(f"Dataset loaded: {len(df)} smartphones")
    print(f"Brands available: {df['Brand'].nunique()}")
    print("Feature normalization complete")
    print("\nBRAND-EXCLUSIVE MODE: When user selects a brand, ONLY that brand will be shown")
    print("No cross-brand recommendations will be made\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)