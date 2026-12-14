#!/usr/bin/env python3
"""
KNN Smartphone Recommendation System - Classification Evaluation (K=5 only)

Task: Predict Price Category (Budget/Mid-Range/Premium/Flagship)
Metrics: Accuracy, Precision, Recall, F1-Score + Confusion Matrix + 5-fold CV
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.pipeline import Pipeline

import matplotlib.pyplot as plt
import seaborn as sns


def categorize_processor(processor):
    """Categorize processor into tiers (1-4). Heuristic string matching."""
    processor_str = str(processor).lower()
    if any(x in processor_str for x in ['8 gen 3', '8 gen 2', '8 elite', 'a17', 'a16', '9000s', '9010', '9400', 'a18']):
        return 4
    elif any(x in processor_str for x in ['8 gen 1', '8+', 'a15', 'a14', '8100', '8200', '8300', '9200', 'dimensity 9']):
        return 3
    elif any(x in processor_str for x in ['7 gen', '778g', '780g', '695', '6100', '7025', '7300', 'helio g99', 'helio g96', 'dimensity 7', 'dimensity 8']):
        return 2
    else:
        return 1


def categorize_price(price):
    """Categorize phones into price segments."""
    if price < 300:
        return 'Budget'
    elif price < 600:
        return 'Mid-Range'
    elif price < 1000:
        return 'Premium'
    else:
        return 'Flagship'


def preprocess_data(df):
    """Preprocess dataset and create model features + target."""
    print("🔄 Preprocessing data...")

    # Handle missing values (basic strategy)
    df['ROM'] = df['ROM'].fillna(0)
    df['Launched Price (USA)'] = df['Launched Price (USA)'].fillna(df['Launched Price (USA)'].median())
    df['Front Camera'] = df['Front Camera'].fillna(df['Front Camera'].median())
    df['Back Camera'] = df['Back Camera'].fillna(df['Back Camera'].median())
    df['Battery Capacity'] = df['Battery Capacity'].fillna(df['Battery Capacity'].median())
    df['Screen Size'] = df['Screen Size'].fillna(df['Screen Size'].median())
    df['RAM'] = df['RAM'].fillna(df['RAM'].median())

    # Feature engineering
    df['price_raw'] = df['Launched Price (USA)']
    df['ram_raw'] = df['RAM']
    df['storage_raw'] = df['ROM']
    df['camera_score_raw'] = (df['Front Camera'] + df['Back Camera']) / 2
    df['battery_raw'] = df['Battery Capacity']
    df['screen_raw'] = df['Screen Size']
    df['processor_tier'] = df['Processor'].apply(categorize_processor)

    # Target
    df['price_category'] = df['price_raw'].apply(categorize_price)

    print("✅ Preprocessing complete")
    print("\n📊 Price Category Distribution:")
    print(df['price_category'].value_counts().to_string())

    return df


def plot_confusion_matrix(y_true, y_pred, labels, save_path='confusion_matrix.png'):
    """Plot and save confusion matrix (labels ordered)."""
    print("\n📊 Generating Confusion Matrix...")

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title('Confusion Matrix - KNN Price Category Prediction (K=5)', fontsize=14, fontweight='bold')
    plt.ylabel('Actual Category', fontsize=12)
    plt.xlabel('Predicted Category', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Confusion matrix saved to: {save_path}")


def test_individual_predictions(df, model, scaler, feature_cols, n_samples=3):
    """Show a few sample predictions using the SAME scaler + model (no leakage)."""
    print("\n" + "=" * 80)
    print("  🧪 INDIVIDUAL PREDICTION EXAMPLES")
    print("=" * 80)

    test_phones = df.sample(n=n_samples, random_state=42)

    for i, (_, phone) in enumerate(test_phones.iterrows(), 1):
        print(f"\n📱 Example {i}: {phone.get('Brand', '')} {phone.get('Model', '')}".strip())
        print(f"   Actual Price: ${phone['price_raw']:.0f}")
        print(f"   Actual Category: {phone['price_category']}")

        features = phone[feature_cols].values.astype(float).reshape(1, -1)
        features_scaled = scaler.transform(features)

        predicted_category = model.predict(features_scaled)[0]
        print(f"   Predicted Category: {predicted_category}")

        print("   ✅ CORRECT" if predicted_category == phone['price_category'] else "   ❌ INCORRECT")


def main():
    K = 5  # <- Only evaluate K=5

    print("=" * 80)
    print("  KNN SMARTPHONE CLASSIFICATION EVALUATION (K=5)")
    print("  Metrics: Accuracy, Precision, Recall, F1-Score")
    print("=" * 80)

    # Load data
    print("\n📄 Loading dataset...")
    df = pd.read_csv('smartphones.csv')
    print(f"✅ Loaded {len(df)} smartphones")

    # Preprocess
    df = preprocess_data(df)

    # Features (exclude price itself)
    feature_cols = [
        'ram_raw', 'storage_raw', 'camera_score_raw',
        'battery_raw', 'screen_raw', 'processor_tier'
    ]
    X = df[feature_cols].astype(float)
    y = df['price_category']

    print("\n📊 Dataset Info:")
    print(f"  Total phones: {len(df)}")
    print(f"  Features used: {len(feature_cols)}")
    print(f"  Features: {', '.join(feature_cols)}")
    print("  Target: Price Category (Budget/Mid-Range/Premium/Flagship)")

    # Split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n📊 Data Split:")
    print(f"  Training set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Testing set: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")

    # Scale (fit on train only)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("\n✅ Features normalized using MinMaxScaler (fit on training set only)")

    # Train model (K=5)
    knn = KNeighborsClassifier(n_neighbors=K, metric='euclidean')
    knn.fit(X_train_scaled, y_train)

    # Predict
    y_pred = knn.predict(X_test_scaled)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print("\n" + "=" * 80)
    print(f"  📈 PERFORMANCE METRICS (K={K})")
    print("=" * 80)
    print(f"\n  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")

    print("\n📋 Detailed Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix (label order fixed)
    labels = ['Budget', 'Mid-Range', 'Premium', 'Flagship']
    plot_confusion_matrix(y_test, y_pred, labels=labels, save_path='confusion_matrix.png')

    # 5-fold cross validation WITH pipeline (proper scaling in CV)
    print("\n" + "=" * 80)
    print("  🔄 CROSS-VALIDATION (5-Fold, Proper Scaling)")
    print("=" * 80)

    pipeline = Pipeline([
        ('scaler', MinMaxScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=K, metric='euclidean'))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')

    for i, s in enumerate(cv_scores, 1):
        print(f"  Fold {i}: {s:.4f} ({s*100:.2f}%)")
    print(f"\n  Mean Accuracy: {cv_scores.mean():.4f} ({cv_scores.mean()*100:.2f}%)")
    print(f"  Std Deviation: {cv_scores.std():.4f}")

    # Show a few individual predictions (uses same scaler/model)
    test_individual_predictions(df, knn, scaler, feature_cols, n_samples=3)

    # Export metrics to CSV (single row)
    results_df = pd.DataFrame([{
        'K': K,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'CV_Mean_Accuracy': cv_scores.mean(),
        'CV_Std': cv_scores.std()
    }])
    results_df.to_csv('knn_evaluation_k5.csv', index=False)
    print("\n✅ Results exported to: knn_evaluation_k5.csv")

    print("\n" + "=" * 80)
    print("  ✅ EVALUATION COMPLETE (K=5)")
    print("=" * 80)


if __name__ == "__main__":
    import os
    if not os.path.exists('smartphones.csv'):
        print("❌ Error: smartphones.csv not found!")
        input("\nPress Enter to exit...")
    else:
        main()
        input("\nPress Enter to exit...")
