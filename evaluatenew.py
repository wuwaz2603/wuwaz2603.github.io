#!/usr/bin/env python3
"""
Content-based Smartphone Recommender Evaluation (KNN Neighbors, K=5)

Ranking Metrics:
- Precision@K
- Recall@K
- NDCG@K
- MAP@K

Proxy ground truth:
Relevant = same price_category as the query phone (from test set)
Recommendations come from train set to avoid leakage.
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors


# -------------------------
# Your existing helpers
# -------------------------
def categorize_processor(processor):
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
    if price < 300:
        return 'Budget'
    elif price < 600:
        return 'Mid-Range'
    elif price < 1000:
        return 'Premium'
    else:
        return 'Flagship'

def preprocess_data(df):
    print("🔄 Preprocessing data...")

    df['ROM'] = df['ROM'].fillna(0)
    df['Launched Price (USA)'] = df['Launched Price (USA)'].fillna(df['Launched Price (USA)'].median())
    df['Front Camera'] = df['Front Camera'].fillna(df['Front Camera'].median())
    df['Back Camera'] = df['Back Camera'].fillna(df['Back Camera'].median())
    df['Battery Capacity'] = df['Battery Capacity'].fillna(df['Battery Capacity'].median())
    df['Screen Size'] = df['Screen Size'].fillna(df['Screen Size'].median())
    df['RAM'] = df['RAM'].fillna(df['RAM'].median())

    df['price_raw'] = df['Launched Price (USA)']
    df['ram_raw'] = df['RAM']
    df['storage_raw'] = df['ROM']
    df['camera_score_raw'] = (df['Front Camera'] + df['Back Camera']) / 2
    df['battery_raw'] = df['Battery Capacity']
    df['screen_raw'] = df['Screen Size']
    df['processor_tier'] = df['Processor'].apply(categorize_processor)

    df['price_category'] = df['price_raw'].apply(categorize_price)

    print("✅ Preprocessing complete")
    print("\n📊 Price Category Distribution:")
    print(df['price_category'].value_counts().to_string())

    return df


# -------------------------
# Ranking metrics
# -------------------------
def precision_at_k(rels, k):
    rels = rels[:k]
    return np.sum(rels) / k

def recall_at_k(rels, total_relevant, k):
    rels = rels[:k]
    if total_relevant == 0:
        return 0.0
    return np.sum(rels) / total_relevant

def dcg_at_k(rels, k):
    rels = rels[:k]
    return np.sum([rel / np.log2(i + 2) for i, rel in enumerate(rels)])

def ndcg_at_k(rels, total_relevant, k):
    # ideal rels: all 1s first
    ideal = [1] * min(total_relevant, k) + [0] * max(0, k - min(total_relevant, k))
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(rels, k) / idcg

def average_precision_at_k(rels, total_relevant, k):
    rels = rels[:k]
    if total_relevant == 0:
        return 0.0
    hit_count = 0
    precisions = []
    for i, r in enumerate(rels, 1):
        if r == 1:
            hit_count += 1
            precisions.append(hit_count / i)
    if len(precisions) == 0:
        return 0.0
    # Normal AP uses total relevant (not just within K), but common to cap at K
    return np.sum(precisions) / min(total_relevant, k)


def main():
    REC_K = 5  # top-K recommendations

    print("=" * 80)
    print(f"  SMARTPHONE RECOMMENDER EVALUATION (Top-{REC_K})")
    print("  Metrics: Precision@K, Recall@K, NDCG@K, MAP@K")
    print("=" * 80)

    df = pd.read_csv("smartphones.csv")
    df = preprocess_data(df)

    feature_cols = [
        'ram_raw', 'storage_raw', 'camera_score_raw',
        'battery_raw', 'screen_raw', 'processor_tier'
    ]

    X = df[feature_cols].astype(float)
    y = df['price_category']  # relevance ground truth label

    # Split: recommend from TRAIN only, queries from TEST
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale (fit on train only)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # NearestNeighbors for recommendation
    nn = NearestNeighbors(
        n_neighbors=REC_K,
        metric="euclidean"
    )
    nn.fit(X_train_scaled)

    # Precompute how many relevant items exist in TRAIN for each category
    train_cat_counts = y_train.value_counts().to_dict()

    precisions, recalls, ndcgs, maps = [], [], [], []

    # Evaluate each test phone as a query
    distances, indices = nn.kneighbors(X_test_scaled, return_distance=True)

    for q_idx, neigh_idxs in enumerate(indices):
        query_cat = y_test.iloc[q_idx]

        # Total relevant items available in candidate pool (TRAIN)
        total_relevant = train_cat_counts.get(query_cat, 0)

        # Binary relevance list for ranked recommendations
        rec_cats = y_train.iloc[neigh_idxs].tolist()
        rels = [1 if c == query_cat else 0 for c in rec_cats]

        precisions.append(precision_at_k(rels, REC_K))
        recalls.append(recall_at_k(rels, total_relevant, REC_K))
        ndcgs.append(ndcg_at_k(rels, total_relevant, REC_K))
        maps.append(average_precision_at_k(rels, total_relevant, REC_K))

    print("\n" + "=" * 80)
    print("  📈 RESULTS (Averaged over all test queries)")
    print("=" * 80)
    print(f"\n  Precision@{REC_K}: {np.mean(precisions):.4f}")
    print(f"  Recall@{REC_K}:    {np.mean(recalls):.4f}")
    print(f"  NDCG@{REC_K}:      {np.mean(ndcgs):.4f}")
    print(f"  MAP@{REC_K}:       {np.mean(maps):.4f}")

    # Export
    out = pd.DataFrame([{
        f"Precision@{REC_K}": np.mean(precisions),
        f"Recall@{REC_K}": np.mean(recalls),
        f"NDCG@{REC_K}": np.mean(ndcgs),
        f"MAP@{REC_K}": np.mean(maps),
        "test_queries": len(X_test),
        "train_items": len(X_train),
    }])
    out.to_csv(f"recommender_metrics_top{REC_K}.csv", index=False)
    print(f"\n✅ Exported: recommender_metrics_top{REC_K}.csv")

    # Optional: show 1 example query + its recommendations
    print("\n" + "=" * 80)
    print("  🔎 EXAMPLE QUERY + RECOMMENDATIONS")
    print("=" * 80)

    example_i = 0
    query_phone = df_test.iloc[example_i]
    print(f"\nQuery: {query_phone.get('Brand','')} {query_phone.get('Model','')}".strip())
    print(f"Query Category: {y_test.iloc[example_i]}")

    neigh_idxs = indices[example_i]
    recs = df_train.iloc[neigh_idxs][['Brand', 'Model', 'price_raw', 'price_category']].copy()
    recs['distance'] = distances[example_i]
    print("\nTop Recommendations:")
    print(recs.to_string(index=False))


if __name__ == "__main__":
    import os
    if not os.path.exists("smartphones.csv"):
        print("❌ Error: smartphones.csv not found!")
        input("\nPress Enter to exit...")
    else:
        main()
        input("\nPress Enter to exit...")
