#!/usr/bin/env python3
"""
Simplified Clustering Pipeline for CCPC Chinese Poetry

Features:
- Loads the combined poem sentiment scores CSV.
- Subsamples 20,000 poems for feasible local execution.
- Generates semantic features using shibing624/text2vec-base-chinese.
- Generates morphological structure features (char count, line length var, etc.).
- Reduces dimensionality with UMAP.
- Clusters with HDBSCAN and KMeans.
- Analyzes results by sentiment, dynasty, and structure.
- Saves visualizations and summaries.
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sentence_transformers import SentenceTransformer
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import hdbscan
import umap

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Config
DATA_PATH = Path("CCPC/sentiment_outputs/ccpc_poem_sentiment_scores.csv")
OUTPUT_DIR = Path("CCPC/clustering_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_SIZE = 20000 
EMBEDDING_MODEL_NAME = "shibing624/text2vec-base-chinese"
RANDOM_STATE = 42

def extract_structural_features(df):
    """Calculate structural features for poetry interpretation."""
    features = []
    for _, row in df.iterrows():
        content = str(row['content'])
        # Original content is split by |
        lines = [line.strip() for line in content.split('|') if line.strip()]
        
        char_count = sum(len(line) for line in lines)
        line_count = len(lines)
        if line_count == 0:
            avg_chars_per_line = 0
            line_len_variance = 0
        else:
            avg_chars_per_line = char_count / line_count
            line_len_variance = np.var([len(line) for line in lines])
            
        all_chars = "".join(lines)
        unique_char_ratio = len(set(all_chars)) / len(all_chars) if all_chars else 0
        
        features.append({
            'char_count': char_count,
            'line_count': line_count,
            'avg_chars_per_line': avg_chars_per_line,
            'line_length_variance': line_len_variance,
            'unique_char_ratio': unique_char_ratio
        })
    return pd.DataFrame(features, index=df.index)

def main():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    if len(df) > SAMPLE_SIZE:
        print(f"Subsampling to {SAMPLE_SIZE} records for clustering feasibility...")
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).copy()
    
    df.reset_index(drop=True, inplace=True)
    print(f"Data shape: {df.shape}")
    
    print("\n--- 1. Feature Engineering ---")
    print("Extracting structural features...")
    df_struct = extract_structural_features(df)
    
    print(f"Loading embedding model ({EMBEDDING_MODEL_NAME})...")
    df['content_for_model'] = df['content'].fillna("").apply(lambda x: str(x).replace('|', '。'))
    texts = df['content_for_model'].tolist()
    
    # We load the sentence transformer model
    # shibing624/text2vec-base-chinese is ~400MB and very good for Chinese
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    print(f"Generating embeddings for {len(texts)} poems... (this may take a few minutes)")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=128)
    
    print("Normalizing features...")
    # Scale structural features
    scaler = StandardScaler()
    struct_scaled = scaler.fit_transform(df_struct)
    
    # We want semantics to dominate, structure to nuance.
    # UMAP on concat embeddings to reduce dims
    X_combined = np.hstack([embeddings, struct_scaled * 0.2]) # downweight struct slightly
    
    print("\n--- 2. Dimensionality Reduction ---")
    print("Running UMAP to reduce to 5 dimensions for clustering...")
    reducer_cluster = umap.UMAP(n_neighbors=15, n_components=5, metric='cosine', random_state=RANDOM_STATE)
    umap_cluster_embeddings = reducer_cluster.fit_transform(X_combined)

    print("Running UMAP to reduce to 2 dimensions for visualization...")
    reducer_viz = umap.UMAP(n_neighbors=15, n_components=2, metric='cosine', random_state=RANDOM_STATE)
    umap_viz_embeddings = reducer_viz.fit_transform(X_combined)
    df['umap_x'] = umap_viz_embeddings[:, 0]
    df['umap_y'] = umap_viz_embeddings[:, 1]
    
    print("\n--- 3. Clustering ---")
    print("Running HDBSCAN...")
    hdbscan_clusterer = hdbscan.HDBSCAN(
        min_cluster_size=100, 
        min_samples=15,
        metric='euclidean'
    )
    df['cluster_hdbscan'] = hdbscan_clusterer.fit_predict(umap_cluster_embeddings)
    hdbscan_n_clusters = len(set(df['cluster_hdbscan'])) - (1 if -1 in df['cluster_hdbscan'].values else 0)
    hdbscan_noise = (df['cluster_hdbscan'] == -1).sum() / len(df)
    print(f"HDBSCAN found {hdbscan_n_clusters} clusters. Noise fraction: {hdbscan_noise:.2%}")
    
    print(f"Running KMeans (baseline, n_clusters={max(hdbscan_n_clusters, 8)})...")
    k = max(hdbscan_n_clusters, 8)
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init='auto')
    df['cluster_kmeans'] = kmeans.fit_predict(umap_cluster_embeddings)
    
    # Evaluate silhouette
    # HDBSCAN silhouette (ignoring noise)
    hdbscan_mask = df['cluster_hdbscan'] != -1
    if hdbscan_mask.sum() > 0 and hdbscan_n_clusters > 1:
        sil_hdbscan = silhouette_score(umap_cluster_embeddings[hdbscan_mask], df.loc[hdbscan_mask, 'cluster_hdbscan'])
    else:
        sil_hdbscan = -1

    sil_kmeans = silhouette_score(umap_cluster_embeddings, df['cluster_kmeans'])
    print(f"Silhouette Score -> HDBSCAN (non-noise): {sil_hdbscan:.4f} | KMeans: {sil_kmeans:.4f}")
    
    # Decide which one to use
    if hdbscan_n_clusters >= 3 and hdbscan_noise < 0.6:
        chosen_algo = "HDBSCAN"
        df['cluster'] = df['cluster_hdbscan']
        df['is_noise'] = df['cluster'] == -1
    else:
        chosen_algo = "KMeans"
        print("Falling back to KMeans since HDBSCAN resulted in too much noise or too few clusters.")
        df['cluster'] = df['cluster_kmeans']
        df['is_noise'] = False
        
    print(f"\n=> Using {chosen_algo} as final cluster assignment.")
    
    # Add struct features to df for saving
    for col in df_struct.columns:
        df[col] = df_struct[col]

    # Save assignments
    cluster_out = OUTPUT_DIR / "poem_clusters.csv"
    df.to_csv(cluster_out, index=False)
    print(f"Poem-level cluster assignments saved to {cluster_out}")
    
    print("\n--- 4. Visualizations & Outputs ---")
    sns.set_style("whitegrid")
    
    # 4A. Scatter plot
    plt.figure(figsize=(10, 8))
    scatter = sns.scatterplot(
        data=df[~df['is_noise']], x='umap_x', y='umap_y', 
        hue='cluster', palette='tab20', s=15, alpha=0.8, legend='full'
    )
    if 'is_noise' in df.columns and df['is_noise'].sum() > 0:
        sns.scatterplot(
            data=df[df['is_noise']], x='umap_x', y='umap_y', 
            color='lightgray', s=5, alpha=0.3, label='Noise', zorder=0
        )
    plt.title(f"UMAP Projection colored by {chosen_algo} Clusters")
    plt.savefig(OUTPUT_DIR / "umap_clusters.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4B. Cluster Insights Summary
    # Group by valid clusters
    valid_df = df[~df['is_noise']]
    cluster_stats = valid_df.groupby('cluster').agg(
        num_poems=('content', 'count'),
        avg_sentiment=('sentiment_score', 'mean'),
        avg_char_count=('char_count', 'mean'),
        avg_lines=('line_count', 'mean'),
        top_dynasty=('dynasty', lambda x: x.mode()[0] if not x.mode().empty else 'Unknown')
    ).reset_index()
    
    cluster_stats.to_csv(OUTPUT_DIR / "cluster_summary_stats.csv", index=False)
    
    # 4C. Bar chart: Sentiment by Cluster
    plt.figure(figsize=(12, 6))
    cluster_stats_sorted = cluster_stats.sort_values('avg_sentiment', ascending=False)
    sns.barplot(data=cluster_stats_sorted, x='cluster', y='avg_sentiment', order=cluster_stats_sorted['cluster'])
    plt.title("Average Sentiment Score per Cluster")
    plt.xlabel("Cluster ID")
    plt.ylabel("Sentiment Score (0-100)")
    plt.ylim(0, 100)
    plt.savefig(OUTPUT_DIR / "sentiment_by_cluster.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4D. Stacked Bar Chart: Dynasty distribution across clusters
    dynasty_cluster_counts = valid_df.groupby(['cluster', 'dynasty']).size().unstack(fill_value=0)
    # Normalize per cluster
    dynasty_cluster_pct = dynasty_cluster_counts.div(dynasty_cluster_counts.sum(axis=1), axis=0) * 100
    
    ax = dynasty_cluster_pct.plot(kind='bar', stacked=True, figsize=(14, 7), colormap='Set3')
    plt.title("Dynasty Distribution within each Cluster (%)")
    plt.xlabel("Cluster ID")
    plt.ylabel("Percentage of Poems")
    plt.legend(title="Dynasty", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "dynasty_dist_by_cluster.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nProcessing complete! Check clustering_outputs/ for CSVs and plots.")

if __name__ == "__main__":
    main()
