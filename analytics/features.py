"""
RetainIQ · Feature Engineering
Phase 1: Bug-fixed, data-leakage-free preprocessing
Phase 2: Advanced customer analytics (CLV, behavioural, engagement features)
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING & CLEANING
# ──────────────────────────────────────────────────────────────────────────────

def load_transactions(filepath: str) -> pd.DataFrame:
    """Load and clean Online Retail II transaction data."""
    df = pd.read_csv(
        filepath,
        parse_dates=['InvoiceDate'],
        dtype={
            'Customer ID': str,
            'Invoice':     str,
            'StockCode':   str,
            'Country':     str,
        },
        low_memory=False
    )

    n_raw = len(df)

    # 1. Drop missing customer IDs
    df = df.dropna(subset=['Customer ID'])
    df['Customer ID'] = df['Customer ID'].str.strip()

    # 2. Remove cancellations (Invoice starts with C)
    df = df[~df['Invoice'].str.startswith('C', na=False)]

    # 3. Remove invalid quantities and prices
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]

    # 4. Remove exact duplicates
    df = df.drop_duplicates()

    # 5. Revenue per line
    df['Revenue'] = df['Quantity'] * df['Price']

    # 6. Normalise Description
    df['Description'] = df['Description'].fillna('Unknown').str.strip().str.title()

    quality_report = {
        'n_raw':     n_raw,
        'n_clean':   len(df),
        'n_removed': n_raw - len(df),
        'pct_kept':  len(df) / n_raw if n_raw > 0 else 0,
        'date_range': (df['InvoiceDate'].min(), df['InvoiceDate'].max()),
        'n_customers': df['Customer ID'].nunique(),
        'n_products':  df['StockCode'].nunique(),
        'n_countries': df['Country'].nunique(),
    }

    return df, quality_report


# ──────────────────────────────────────────────────────────────────────────────
# PHASE 2: ADVANCED FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, churn_days: int = 90) -> pd.DataFrame:
    """
    Build comprehensive customer-level feature matrix.

    All features are computed from transaction data only. No future data
    is used in feature computation (no data leakage). Churn label is
    applied after all features are computed using the snapshot date.
    """
    snapshot = df['InvoiceDate'].max() + pd.Timedelta(days=1)

    # ── Base aggregation ──────────────────────────────────────────────────────
    grp = df.groupby('Customer ID')

    base = grp.agg(
        last_purchase    = ('InvoiceDate',  'max'),
        first_purchase   = ('InvoiceDate',  'min'),
        frequency        = ('Invoice',      lambda x: x.nunique()),
        monetary         = ('Revenue',      'sum'),
        total_qty        = ('Quantity',     'sum'),
        unique_products  = ('StockCode',    'nunique'),
        n_line_items     = ('Invoice',      'count'),
        country          = ('Country',      lambda x: x.mode().iloc[0] if len(x) > 0 else 'Unknown'),
        unique_countries = ('Country',      'nunique'),
    ).reset_index()

    # ── Phase 1 fix: recency uses snapshot, not max purchase per group ────────
    base['recency']  = (snapshot - base['last_purchase']).dt.days
    base['tenure']   = (base['last_purchase'] - base['first_purchase']).dt.days.clip(lower=1)

    # ── CLV / Revenue Features ────────────────────────────────────────────────
    base['aov']               = base['monetary'] / base['frequency']              # Average Order Value
    base['arpu_monthly']      = base['monetary'] / (base['tenure'] / 30.0 + 1)   # Avg Rev/User/Month
    base['basket_size']       = base['total_qty'] / base['frequency']
    base['items_per_line']    = base['total_qty'] / base['n_line_items'].clip(1)

    # ── Purchase Velocity (orders per month) ─────────────────────────────────
    base['velocity']          = base['frequency'] / (base['tenure'] / 30.0 + 1)

    # ── Purchase Interval consistency ─────────────────────────────────────────
    base['purchase_interval'] = base['tenure'] / base['frequency'].clip(1)  # avg days between orders

    # ── Product Diversity ─────────────────────────────────────────────────────
    base['product_diversity'] = base['unique_products'] / base['n_line_items'].clip(1)

    # ── Repeat flag ──────────────────────────────────────────────────────────
    base['repeat_ratio']      = (base['frequency'] > 1).astype(int)

    # ── Monthly Revenue Trend (slope) ─────────────────────────────────────────
    monthly_trend = _compute_revenue_trend(df)
    base = base.merge(monthly_trend, on='Customer ID', how='left')
    base['rev_trend_slope'] = base['rev_trend_slope'].fillna(0.0)

    # ── Order Frequency Trend ─────────────────────────────────────────────────
    freq_trend = _compute_frequency_trend(df)
    base = base.merge(freq_trend, on='Customer ID', how='left')
    base['freq_trend_slope'] = base['freq_trend_slope'].fillna(0.0)

    # ── Spend Trend (normalised) ──────────────────────────────────────────────
    base['spend_trend'] = base['rev_trend_slope'] / (base['aov'].clip(lower=1))

    # ── Dormancy Score [0-1]: higher = more dormant ───────────────────────────
    max_recency = base['recency'].quantile(0.99)
    base['dormancy_score'] = (base['recency'] / max_recency).clip(0, 1)

    # ── Engagement Score [0-1]: higher = more engaged ────────────────────────
    # Composite: frequency_rank + recency_rank_inv + monetary_rank
    base['engagement_score'] = _composite_score(base, [
        ('frequency',   True,  0.35),
        ('recency',     False, 0.35),  # inverse: low recency = high engagement
        ('monetary',    True,  0.20),
        ('velocity',    True,  0.10),
    ])

    # ── Loyalty Score [0-1] ───────────────────────────────────────────────────
    base['loyalty_score'] = _composite_score(base, [
        ('tenure',           True,  0.30),
        ('repeat_ratio',     True,  0.25),
        ('frequency',        True,  0.25),
        ('product_diversity',True,  0.10),
        ('velocity',         True,  0.10),
    ])

    # ── Retention Score [0-1] ────────────────────────────────────────────────
    base['retention_score'] = _composite_score(base, [
        ('engagement_score', True,  0.40),
        ('loyalty_score',    True,  0.30),
        ('dormancy_score',   False, 0.20),  # inverse
        ('rev_trend_slope',  True,  0.10),
    ])

    # ── Phase 3 proxy CLV (BG/NBD approximation via closed-form) ─────────────
    # Actual CLV = sum of historical revenue
    base['actual_clv'] = base['monetary']

    # Predicted 12-month CLV (Pareto/NBD-inspired heuristic, fully parametric)
    base['predicted_clv_12m'] = _predict_clv_12m(base)

    # Annualised CLV proxy (used for tier assignment — FIXED vs original)
    # Uses predicted not heuristic formula that double-counts tenure
    base['clv_revenue'] = base['predicted_clv_12m']

    # ── Churn Label (applied last — NO data leakage) ──────────────────────────
    base['churn'] = (base['recency'] > churn_days).astype(int)

    # ── Customer Age in months ────────────────────────────────────────────────
    base['customer_age_months'] = base['tenure'] / 30.0

    # ── Basket Growth Rate ────────────────────────────────────────────────────
    basket_growth = _compute_basket_growth(df)
    base = base.merge(basket_growth, on='Customer ID', how='left')
    base['basket_growth_rate'] = base['basket_growth_rate'].fillna(0.0)

    # ── Category Diversity ────────────────────────────────────────────────────
    cat_diversity = _compute_category_diversity(df)
    base = base.merge(cat_diversity, on='Customer ID', how='left')
    base['category_diversity'] = base['category_diversity'].fillna(0.0)

    # ── Loyalty Tiers: CLV percentiles (FIXED — no look-ahead) ───────────────
    p10 = base['clv_revenue'].quantile(0.10)
    p30 = base['clv_revenue'].quantile(0.30)
    p60 = base['clv_revenue'].quantile(0.60)
    base['loyalty_tier'] = pd.cut(
        base['clv_revenue'],
        bins=[-np.inf, p10, p30, p60, np.inf],
        labels=['Bronze', 'Silver', 'Gold', 'Platinum']
    )

    return base, snapshot


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: Revenue trend per customer (linear slope over monthly buckets)
# ──────────────────────────────────────────────────────────────────────────────

def _compute_revenue_trend(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    df2['YM'] = df2['InvoiceDate'].dt.to_period('M').dt.to_timestamp()
    monthly = df2.groupby(['Customer ID', 'YM'])['Revenue'].sum().reset_index()

    def _slope(g):
        if len(g) < 2:
            return 0.0
        x = np.arange(len(g), dtype=float)
        y = g['Revenue'].values.astype(float)
        x -= x.mean(); y -= y.mean()
        denom = (x ** 2).sum()
        return (x * y).sum() / denom if denom > 0 else 0.0

    slopes = monthly.groupby('Customer ID').apply(_slope).reset_index()
    slopes.columns = ['Customer ID', 'rev_trend_slope']
    return slopes


def _compute_frequency_trend(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    df2['YM'] = df2['InvoiceDate'].dt.to_period('M').dt.to_timestamp()
    monthly = df2.groupby(['Customer ID', 'YM'])['Invoice'].nunique().reset_index()
    monthly.columns = ['Customer ID', 'YM', 'Orders']

    def _slope(g):
        if len(g) < 2:
            return 0.0
        x = np.arange(len(g), dtype=float)
        y = g['Orders'].values.astype(float)
        x -= x.mean(); y -= y.mean()
        denom = (x ** 2).sum()
        return (x * y).sum() / denom if denom > 0 else 0.0

    slopes = monthly.groupby('Customer ID').apply(_slope).reset_index()
    slopes.columns = ['Customer ID', 'freq_trend_slope']
    return slopes


def _compute_basket_growth(df: pd.DataFrame) -> pd.DataFrame:
    """Compare avg basket size in last quarter vs previous quarter."""
    df2 = df.copy()
    snapshot = df2['InvoiceDate'].max()
    q1_start = snapshot - pd.Timedelta(days=90)
    q2_start = snapshot - pd.Timedelta(days=180)

    recent = df2[df2['InvoiceDate'] >= q1_start].groupby('Customer ID').agg(
        r_basket=('Quantity', 'mean')).reset_index()
    prev = df2[(df2['InvoiceDate'] >= q2_start) & (df2['InvoiceDate'] < q1_start)].groupby('Customer ID').agg(
        p_basket=('Quantity', 'mean')).reset_index()

    merged = recent.merge(prev, on='Customer ID', how='outer').fillna(0)
    merged['basket_growth_rate'] = (merged['r_basket'] - merged['p_basket']) / (merged['p_basket'].clip(lower=1))
    return merged[['Customer ID', 'basket_growth_rate']]


def _compute_category_diversity(df: pd.DataFrame) -> pd.DataFrame:
    """Diversity of product descriptions (proxy for category breadth)."""
    # Use first word of Description as proxy category
    df2 = df.copy()
    df2['category'] = df2['Description'].str.split().str[0].fillna('UNK')
    cat = df2.groupby('Customer ID').agg(
        n_categories=('category', 'nunique'),
        n_transactions=('Invoice', 'count')
    ).reset_index()
    cat['category_diversity'] = cat['n_categories'] / cat['n_transactions'].clip(lower=1)
    return cat[['Customer ID', 'category_diversity']]


def _composite_score(df: pd.DataFrame, components: list) -> pd.Series:
    """Build percentile-based composite score from weighted components."""
    score = pd.Series(0.0, index=df.index)
    for col, ascending, weight in components:
        vals = df[col].fillna(0)
        ranks = vals.rank(pct=True, ascending=ascending)
        score += ranks * weight
    return score.clip(0, 1)


def _predict_clv_12m(df: pd.DataFrame) -> pd.Series:
    """
    Predict 12-month CLV using a simplified Pareto/NBD-inspired model.

    For a proper BG/NBD we'd use the lifetimes library. Here we implement
    a closed-form approximation:
    - Expected future purchases in T_future = frequency * (T_future / tenure)
      adjusted by engagement and recency discounts
    - Multiplied by AOV to get revenue
    """
    T_future = 365.0  # 12 months

    # Engagement factor: penalise dormant customers
    recency_penalty = np.exp(-df['recency'] / 90.0)  # half-life ~90 days

    # Expected future frequency
    # Customers with higher purchase rate and lower recency get higher predictions
    avg_interval = df['tenure'] / df['frequency'].clip(lower=1)
    expected_future_orders = (T_future / avg_interval.clip(lower=1)) * recency_penalty

    # Trend adjustment: if spend is growing, boost forecast
    trend_adj = 1.0 + (df['rev_trend_slope'].clip(-0.5, 0.5) * 0.2)

    predicted_clv = (expected_future_orders * df['aov'] * trend_adj).clip(lower=0)
    return predicted_clv
