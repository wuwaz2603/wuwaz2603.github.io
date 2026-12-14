#!/usr/bin/env python3
"""
Check Normalization Results - Smartphone Dataset
Shows before/after normalization and exports to CSV
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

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

def preprocess_and_show_normalization(csv_file='smartphones.csv'):
    """
    Load data, normalize it, and show results
    """
    print("="*80)
    print("  📊 SMARTPHONE DATASET NORMALIZATION ANALYSIS")
    print("="*80)
    
    # Load dataset
    print(f"\n📄 Loading: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"✅ Loaded {len(df)} rows\n")
    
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
    
    print("="*80)
    print("  🔢 BEFORE NORMALIZATION (Raw Values)")
    print("="*80)
    
    raw_features = ['price_raw', 'ram_raw', 'storage_raw', 'camera_score_raw', 
                    'battery_raw', 'screen_raw', 'processor_tier']
    
    for feature in raw_features:
        print(f"\n{feature.upper().replace('_', ' ')}:")
        print(f"  Min:    {df[feature].min():.2f}")
        print(f"  Max:    {df[feature].max():.2f}")
        print(f"  Mean:   {df[feature].mean():.2f}")
        print(f"  Median: {df[feature].median():.2f}")
    
    # Normalize features using MinMaxScaler
    print("\n" + "="*80)
    print("  🎯 APPLYING MIN-MAX NORMALIZATION (0-1 range)")
    print("="*80)
    
    feature_scalers = {}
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
        print(f"✅ Normalized {raw_col} → {norm_col}")
    
    # Processor tier is already 1-4, normalize to 0-1
    df['processor_normalized'] = (df['processor_tier'] - 1) / 3
    print(f"✅ Normalized processor_tier → processor_normalized")
    
    print("\n" + "="*80)
    print("  ✨ AFTER NORMALIZATION (Scaled 0-1)")
    print("="*80)
    
    normalized_features = ['price_normalized', 'ram_normalized', 'storage_normalized', 
                          'camera_normalized', 'battery_normalized', 'screen_normalized', 
                          'processor_normalized']
    
    for feature in normalized_features:
        print(f"\n{feature.upper().replace('_', ' ')}:")
        print(f"  Min:    {df[feature].min():.4f}")
        print(f"  Max:    {df[feature].max():.4f}")
        print(f"  Mean:   {df[feature].mean():.4f}")
        print(f"  Median: {df[feature].median():.4f}")
    
    # Show sample comparison
    print("\n" + "="*80)
    print("  📋 SAMPLE COMPARISON: First 5 Phones")
    print("="*80)
    
    sample_cols = ['Brand', 'Model', 'price_raw', 'price_normalized', 
                   'ram_raw', 'ram_normalized', 'battery_raw', 'battery_normalized']
    print("\n" + df[sample_cols].head(5).to_string(index=False))
    
    # Export results
    output_file = 'normalization_results.csv'
    export_cols = ['Brand', 'Model'] + raw_features + normalized_features
    df[export_cols].to_csv(output_file, index=False)
    print(f"\n✅ Exported normalization results to: {output_file}")
    
    # Create comparison visualization data
    print("\n" + "="*80)
    print("  📊 NORMALIZATION TRANSFORMATION FORMULAS")
    print("="*80)
    
    print("\nMin-Max Normalization Formula:")
    print("  normalized_value = (value - min) / (max - min)")
    print("\nExample for Price:")
    min_price = df['price_raw'].min()
    max_price = df['price_raw'].max()
    example_price = 800
    normalized_example = (example_price - min_price) / (max_price - min_price)
    print(f"  Original: ${example_price}")
    print(f"  Min: ${min_price:.2f}, Max: ${max_price:.2f}")
    print(f"  Normalized: ({example_price} - {min_price:.2f}) / ({max_price:.2f} - {min_price:.2f}) = {normalized_example:.4f}")
    
    # Show scaler parameters
    print("\n" + "="*80)
    print("  🔧 SCALER PARAMETERS (stored in memory)")
    print("="*80)
    
    for raw_col, scaler in feature_scalers.items():
        print(f"\n{raw_col.upper()}:")
        print(f"  Data Min: {scaler.data_min_[0]:.2f}")
        print(f"  Data Max: {scaler.data_max_[0]:.2f}")
        print(f"  Scale: {scaler.scale_[0]:.6f}")
    
    print("\n" + "="*80)
    print("  ✅ NORMALIZATION COMPLETE")
    print("="*80)
    print(f"\n📁 Files created:")
    print(f"  1. {output_file} - Full normalization results")
    print("\n💡 This normalized data is used in KNN distance calculations")
    print("   All features are now on the same 0-1 scale for fair comparison")
    print("="*80 + "\n")
    
    return df, feature_scalers


def show_normalization_impact():
    """
    Show WHY normalization is important with example
    """
    print("\n" + "="*80)
    print("  ❓ WHY NORMALIZATION IS IMPORTANT")
    print("="*80)
    
    print("\n🔴 WITHOUT Normalization (Raw values):")
    print("  Phone A: Price=$500, RAM=8GB, Battery=4000mAh")
    print("  Phone B: Price=$600, RAM=6GB, Battery=3800mAh")
    print("\n  Distance calculation:")
    print("  √[(600-500)² + (6-8)² + (3800-4000)²]")
    print("  = √[10000 + 4 + 40000]")
    print("  = √50004 ≈ 223.6")
    print("\n  ⚠️ Price dominates! Battery difference (200mAh) has huge impact")
    print("     RAM difference (2GB) is almost ignored")
    
    print("\n🟢 WITH Normalization (0-1 scale):")
    print("  Phone A: Price=0.25, RAM=0.67, Battery=0.60")
    print("  Phone B: Price=0.35, RAM=0.50, Battery=0.55")
    print("\n  Distance calculation:")
    print("  √[(0.35-0.25)² + (0.50-0.67)² + (0.55-0.60)²]")
    print("  = √[0.01 + 0.0289 + 0.0025]")
    print("  = √0.0414 ≈ 0.20")
    print("\n  ✅ All features have equal influence!")
    print("     RAM, Price, and Battery are fairly compared")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    # Check if file exists
    import os
    if not os.path.exists('smartphones.csv'):
        print("❌ Error: smartphones.csv not found!")
        print("   Make sure this script is in the same folder as smartphones.csv")
        input("\nPress Enter to exit...")
    else:
        # Show why normalization matters
        show_normalization_impact()
        
        # Process and show normalization
        df, scalers = preprocess_and_show_normalization()
        
        input("\nPress Enter to exit...")