"""
RetainIQ · Recommendation Engine (Phase 6)

Implements:
  - Item-Item Collaborative Filtering via cosine similarity
  - Matrix Factorization via Truncated SVD (NMF-style)
  - Next Best Product, Category, and Offer recommendations
  - Top-5 personalised recommendations per customer
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import scipy.sparse as sp
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# COLLABORATIVE FILTERING ENGINE
# ──────────────────────────────────────────────────────────────────────────────

class RecommendationEngine:
    """
    Hybrid recommendation engine combining:
      1. Item-Item Collaborative Filtering (purchase co-occurrence)
      2. Matrix Factorization (Truncated SVD on customer-item matrix)
      3. Popularity-based fallback for cold-start customers
    """

    def __init__(self, n_factors: int = 50):
        self.n_factors = n_factors
        self.svd       = TruncatedSVD(n_components=n_factors, random_state=42)
        self.fitted    = False

        # Populated during fit()
        self.customer_idx   = {}  # customer_id → row index
        self.item_idx       = {}  # stockcode → col index
        self.idx_to_item    = {}  # col index → stockcode
        self.item_names     = {}  # stockcode → description
        self.item_matrix    = None
        self.user_factors   = None
        self.item_factors   = None
        self.popularity     = None
        self.category_map   = {}  # stockcode → category

    def fit(self, df_tx: pd.DataFrame, max_items: int = 2000):
        """
        Build customer-item purchase matrix and factorize.

        Args:
            df_tx:     Transaction dataframe (cleaned)
            max_items: Limit to top-N items by popularity to keep matrix manageable
        """
        # ── Item filter: top items by unique customers ──────────────────────
        item_pop = df_tx.groupby('StockCode')['Customer ID'].nunique().sort_values(ascending=False)
        top_items = item_pop.head(max_items).index.tolist()

        df = df_tx[df_tx['StockCode'].isin(top_items)].copy()

        # ── Build lookup maps ────────────────────────────────────────────────
        customers = df['Customer ID'].unique().tolist()
        items     = df['StockCode'].unique().tolist()

        self.customer_idx = {c: i for i, c in enumerate(customers)}
        self.item_idx     = {it: j for j, it in enumerate(items)}
        self.idx_to_item  = {j: it for it, j in self.item_idx.items()}

        # Item names: most frequent description per StockCode
        self.item_names = (
            df.groupby('StockCode')['Description']
            .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else 'Unknown')
            .to_dict()
        )

        # Category (first word of description)
        for code, name in self.item_names.items():
            self.category_map[code] = str(name).split()[0] if name and str(name) != 'nan' else 'General'

        # ── Sparse customer-item matrix (binary: purchased or not) ───────────
        rows, cols, vals = [], [], []
        purchase_counts = df.groupby(['Customer ID', 'StockCode'])['Quantity'].sum().reset_index()

        for _, row in purchase_counts.iterrows():
            cid = row['Customer ID']
            sku = row['StockCode']
            if cid in self.customer_idx and sku in self.item_idx:
                rows.append(self.customer_idx[cid])
                cols.append(self.item_idx[sku])
                vals.append(np.log1p(row['Quantity']))  # log-transform quantity

        n_users = len(customers)
        n_items = len(items)
        self.item_matrix = sp.csr_matrix(
            (vals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)

        # ── Popularity (for cold start) ───────────────────────────────────────
        self.popularity = np.asarray(self.item_matrix.sum(axis=0)).flatten()

        # ── Matrix Factorization ──────────────────────────────────────────────
        n_factors = min(self.n_factors, min(n_users, n_items) - 1)
        self.svd = TruncatedSVD(n_components=n_factors, random_state=42)
        self.user_factors = self.svd.fit_transform(self.item_matrix)
        self.item_factors = self.svd.components_.T  # shape: (n_items, n_factors)

        self.fitted = True
        return self

    def recommend(self, customer_id: str, n: int = 5,
                  exclude_purchased: bool = True) -> list:
        """
        Generate Top-N product recommendations for a customer.

        Returns:
            List of dicts: {rank, stockcode, name, category, score, reason}
        """
        if not self.fitted:
            return self._popularity_recs(n)

        if customer_id not in self.customer_idx:
            return self._popularity_recs(n)

        u_idx = self.customer_idx[customer_id]
        u_vec = self.user_factors[u_idx]

        # Score all items via dot product with latent factors
        scores = self.item_factors @ u_vec

        if exclude_purchased:
            purchased_mask = np.asarray(
                self.item_matrix[u_idx].todense()).flatten() > 0
            scores[purchased_mask] = -np.inf

        top_n_idx = np.argsort(scores)[::-1][:n]

        recs = []
        for rank, idx in enumerate(top_n_idx):
            if scores[idx] == -np.inf:
                continue
            sku  = self.idx_to_item.get(idx, 'Unknown')
            recs.append({
                'rank':      rank + 1,
                'stockcode': sku,
                'name':      self.item_names.get(sku, 'Unknown')[:40],
                'category':  self.category_map.get(sku, 'General'),
                'score':     round(float(scores[idx]), 4),
                'reason':    'Collaborative Filtering',
            })

        # Pad with popularity recs if needed
        if len(recs) < n:
            recs.extend(self._popularity_recs(n - len(recs)))

        return recs[:n]

    def _popularity_recs(self, n: int = 5) -> list:
        """Fallback: most popular items globally."""
        if self.popularity is None or len(self.popularity) == 0:
            return []
        top_idx = np.argsort(self.popularity)[::-1][:n]
        recs = []
        for rank, idx in enumerate(top_idx):
            sku = self.idx_to_item.get(idx, 'Unknown')
            recs.append({
                'rank':      rank + 1,
                'stockcode': sku,
                'name':      self.item_names.get(sku, 'Unknown')[:40],
                'category':  self.category_map.get(sku, 'General'),
                'score':     round(float(self.popularity[idx]), 4),
                'reason':    'Popular Item (Cold Start)',
            })
        return recs

    def get_similar_items(self, stockcode: str, n: int = 5) -> list:
        """Item-item similarity: find products frequently bought together."""
        if not self.fitted or stockcode not in self.item_idx:
            return []

        i_idx = self.item_idx[stockcode]
        i_vec = self.item_factors[i_idx].reshape(1, -1)
        sims  = cosine_similarity(i_vec, self.item_factors).flatten()
        sims[i_idx] = -1  # exclude self

        top_n = np.argsort(sims)[::-1][:n]
        return [
            {
                'stockcode': self.idx_to_item.get(j, '?'),
                'name':      self.item_names.get(self.idx_to_item.get(j,''), 'Unknown')[:40],
                'similarity': round(float(sims[j]), 4),
            }
            for j in top_n
        ]

    def top_category_recs(self, customer_id: str, n: int = 3) -> list:
        """Recommend product categories the customer hasn't explored much."""
        recs = self.recommend(customer_id, n=20, exclude_purchased=True)
        seen_cats = set()
        cat_recs  = []
        for r in recs:
            cat = r['category']
            if cat not in seen_cats:
                seen_cats.add(cat)
                cat_recs.append({'category': cat, 'example': r['name'], 'score': r['score']})
            if len(cat_recs) >= n:
                break
        return cat_recs


# ──────────────────────────────────────────────────────────────────────────────
# BATCH RECOMMENDATIONS FOR DASHBOARD TABLE
# ──────────────────────────────────────────────────────────────────────────────

def batch_recommend(engine: RecommendationEngine,
                    customer_ids: list, n: int = 5) -> pd.DataFrame:
    """Generate recommendations for a list of customers."""
    rows = []
    for cid in customer_ids:
        recs = engine.recommend(cid, n=n)
        for rec in recs:
            rec['Customer ID'] = cid
            rows.append(rec)
    return pd.DataFrame(rows) if rows else pd.DataFrame()
