"""
RetainIQ · Advanced Segmentation (Phase 4)

Implements:
  - t-SNE + DBSCAN clustering (sklearn equivalents of UMAP + HDBSCAN)
  - Behavioral persona generation
  - Automatic segment naming & description
  - Segment analytics: revenue, churn risk, growth opportunity
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# FEATURE SET FOR SEGMENTATION
# ──────────────────────────────────────────────────────────────────────────────
SEG_FEATURES = [
    'recency', 'frequency', 'monetary', 'tenure',
    'aov', 'velocity', 'basket_size', 'product_diversity',
    'engagement_score', 'loyalty_score', 'dormancy_score',
    'rev_trend_slope', 'category_diversity',
]


# ──────────────────────────────────────────────────────────────────────────────
# DIMENSIONALITY REDUCTION
# ──────────────────────────────────────────────────────────────────────────────

def reduce_dimensions(cust_df: pd.DataFrame, method: str = 'pca', n_components: int = 2,
                       random_state: int = 42) -> np.ndarray:
    """
    Reduce customer feature space for visualisation.

    method: 'pca' (fast, deterministic) | 'tsne' (non-linear, slower)
    """
    features = [f for f in SEG_FEATURES if f in cust_df.columns]
    X = cust_df[features].fillna(0).values

    scaler = RobustScaler()  # robust to outliers
    X_scaled = scaler.fit_transform(X)

    if method == 'tsne' and len(X_scaled) <= 5000:
        # t-SNE for non-linear structure (UMAP equivalent available through sklearn)
        perplexity = min(30, len(X_scaled) // 4)
        reducer = TSNE(n_components=n_components, perplexity=perplexity,
                       random_state=random_state, n_iter=500, learning_rate='auto',
                       init='pca')
        return reducer.fit_transform(X_scaled)
    else:
        # PCA fallback (or when dataset is large)
        reducer = PCA(n_components=n_components, random_state=random_state)
        return reducer.fit_transform(X_scaled)


# ──────────────────────────────────────────────────────────────────────────────
# DENSITY-BASED CLUSTERING (HDBSCAN approximation via DBSCAN)
# ──────────────────────────────────────────────────────────────────────────────

def cluster_customers_density(cust_df: pd.DataFrame,
                               eps: float = 0.5,
                               min_samples: int = 5,
                               fallback_k: int = 7) -> np.ndarray:
    """
    Density-based clustering using DBSCAN (sklearn equivalent of HDBSCAN).

    If DBSCAN produces too few clusters, falls back to KMeans.
    """
    features = [f for f in SEG_FEATURES if f in cust_df.columns]
    X = cust_df[features].fillna(0).values

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # Reduce to 10 dims first for better DBSCAN performance
    pca = PCA(n_components=min(10, X_scaled.shape[1]), random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean', n_jobs=-1)
    labels = db.fit_predict(X_pca)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_frac  = (labels == -1).sum() / len(labels)

    # Fall back to KMeans if clustering quality is poor
    if n_clusters < 3 or noise_frac > 0.3:
        km = KMeans(n_clusters=fallback_k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)

    return labels


def cluster_customers_kmeans(cust_df: pd.DataFrame, k: int = 7) -> np.ndarray:
    """KMeans clustering on scaled feature matrix."""
    features = [f for f in SEG_FEATURES if f in cust_df.columns]
    X = cust_df[features].fillna(0).values
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    return km.fit_predict(X_scaled)


# ──────────────────────────────────────────────────────────────────────────────
# BEHAVIORAL PERSONA ASSIGNMENT
# ──────────────────────────────────────────────────────────────────────────────

PERSONA_RULES = [
    # (name, description, condition_fn, priority)
    ('Champions',
     'High-frequency, high-value, recently active. Core revenue drivers.',
     lambda s: s['recency'] < 30  and s['frequency'] > 8  and s['monetary'] > 1500,
     1),
    ('Loyal Customers',
     'Regular purchasers with low churn risk. Long-term relationship customers.',
     lambda s: s['frequency'] > 6  and s['churn_rate'] < 0.15 and s['tenure'] > 200,
     2),
    ('Big Spenders',
     'High monetary value but irregular purchase frequency.',
     lambda s: s['monetary'] > 3000 and s['aov'] > 300,
     3),
    ('Discount Hunters',
     'High order count but low AOV — likely promotion-driven purchases.',
     lambda s: s['frequency'] > 5 and s['aov'] < 80,
     4),
    ('At Risk',
     'Previously active customers showing recency decline. Intervention needed.',
     lambda s: s['churn_rate'] > 0.45 and s['frequency'] > 3,
     5),
    ('Dormant',
     'Long inactive, high historical value — win-back candidates.',
     lambda s: s['recency'] > 180 and s['monetary'] > 500,
     6),
    ('New Customers',
     'Recent acquisitions. Focus on onboarding and second purchase conversion.',
     lambda s: s['frequency'] <= 2 and s['recency'] < 60,
     7),
    ('One-Time Buyers',
     'Single purchase only. Conversion priority for repeat purchase campaigns.',
     lambda s: s['frequency'] == 1,
     8),
    ('Promising',
     'Moderate engagement with growth trajectory. Nurture for loyalty.',
     lambda s: s['frequency'] >= 2 and s['churn_rate'] < 0.30,
     9),
    ('Potential Loyalists',
     'Recent engagement, moderate frequency. Close to Loyal segment.',
     lambda s: True,  # catch-all
     10),
]


def assign_personas(cust_df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Assign behavioral personas to clusters using rule-based matching
    on cluster-level statistics.
    """
    df = cust_df.copy()
    df['cluster'] = labels

    # Compute cluster statistics
    stats = df.groupby('cluster').agg(
        recency     = ('recency',    'mean'),
        frequency   = ('frequency',  'mean'),
        monetary    = ('monetary',   'mean'),
        aov         = ('aov',        'mean'),
        tenure      = ('tenure',     'mean'),
        churn_rate  = ('churn',      'mean'),
        count       = ('Customer ID','count'),
    ).reset_index()

    # Sort clusters by priority of persona matching
    persona_map = {}
    used_personas = set()

    # Sort clusters by monetary desc to assign best personas to best clusters
    stats_sorted = stats.sort_values('monetary', ascending=False)

    for _, row in stats_sorted.iterrows():
        row_d = row.to_dict()
        for name, desc, cond, priority in sorted(PERSONA_RULES, key=lambda x: x[3]):
            if name not in used_personas:
                try:
                    if cond(row_d):
                        persona_map[row_d['cluster']] = (name, desc)
                        used_personas.add(name)
                        break
                except Exception:
                    pass
        if row_d['cluster'] not in persona_map:
            persona_map[row_d['cluster']] = (f"Segment {int(row_d['cluster'])}", "Mixed behaviour segment.")

    df['persona']      = df['cluster'].map(lambda x: persona_map.get(x, ('Unknown',''))[0])
    df['persona_desc'] = df['cluster'].map(lambda x: persona_map.get(x, ('Unknown',''))[1])
    return df, stats, persona_map


# ──────────────────────────────────────────────────────────────────────────────
# SEGMENT ANALYTICS
# ──────────────────────────────────────────────────────────────────────────────

def compute_segment_analytics(df_segmented: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-segment business metrics:
      - Revenue contribution %
      - Churn risk
      - Growth opportunity score
      - Customer count & share
    """
    total_rev = df_segmented['monetary'].sum()

    seg = df_segmented.groupby('persona').agg(
        count           = ('Customer ID',       'count'),
        total_revenue   = ('monetary',          'sum'),
        avg_clv         = ('predicted_clv_12m', 'mean'),
        total_clv       = ('predicted_clv_12m', 'sum'),
        churn_rate      = ('churn',             'mean'),
        avg_recency     = ('recency',           'mean'),
        avg_frequency   = ('frequency',         'mean'),
        avg_engagement  = ('engagement_score',  'mean'),
        avg_loyalty     = ('loyalty_score',     'mean'),
        avg_dormancy    = ('dormancy_score',    'mean'),
    ).reset_index()

    seg['revenue_share']    = seg['total_revenue'] / total_rev
    seg['customer_share']   = seg['count'] / df_segmented.shape[0]

    # Growth opportunity: high engagement + moderate churn risk + not already Champions
    seg['growth_opportunity'] = (
        seg['avg_engagement'] * 0.4
        + (1 - seg['churn_rate']) * 0.3
        + (seg['avg_frequency'] / seg['avg_frequency'].max()) * 0.3
    )

    return seg.sort_values('total_revenue', ascending=False)
