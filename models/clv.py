"""
RetainIQ · CLV Prediction (Phase 3)

Implements:
  - BG/NBD-inspired parametric CLV estimation (no external package required)
  - Gradient Boosting Regressor for ML-based CLV prediction
  - CLV segmentation and distribution analysis
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# FEATURES USED FOR CLV REGRESSION
# ──────────────────────────────────────────────────────────────────────────────
CLV_FEATURES = [
    'recency', 'frequency', 'monetary', 'tenure',
    'aov', 'velocity', 'basket_size', 'product_diversity',
    'engagement_score', 'loyalty_score', 'rev_trend_slope',
    'freq_trend_slope', 'dormancy_score', 'category_diversity',
]


# ──────────────────────────────────────────────────────────────────────────────
# PARAMETRIC BG/NBD-INSPIRED MODEL
# ──────────────────────────────────────────────────────────────────────────────

def predict_clv_parametric(cust_df: pd.DataFrame, T_future: float = 365.0) -> pd.Series:
    """
    Estimate future CLV using a Pareto/NBD-inspired closed-form model.

    Key intuition:
      - A customer is "alive" with probability p_alive ~ f(recency, frequency, tenure)
      - Expected future transactions = p_alive * (avg_rate * T_future)
      - Multiply by AOV for revenue prediction

    This closely mirrors BG/NBD without requiring lifetimes package.
    """
    df = cust_df.copy()

    # Recency ratio: what fraction of tenure elapsed since last purchase?
    recency_ratio = df['recency'] / df['tenure'].clip(lower=1)

    # P(alive) proxy: Bayesian-inspired estimate
    # Higher frequency and lower recency_ratio => more likely alive
    # Uses beta distribution intuition
    alpha = df['frequency'] + 1            # prior: 1 purchase
    beta_  = recency_ratio * df['frequency'] + 1

    # Expected future purchases in T_future days
    avg_interval = df['tenure'] / df['frequency'].clip(lower=1)
    purchase_rate = 1.0 / avg_interval.clip(lower=1)  # purchases per day
    p_alive = alpha / (alpha + beta_)

    expected_orders = p_alive * purchase_rate * T_future

    # Trend adjustment
    trend_boost = 1.0 + (df['rev_trend_slope'].fillna(0).clip(-1, 1) * 0.15)

    predicted = (expected_orders * df['aov'] * trend_boost).clip(lower=0)
    return predicted


# ──────────────────────────────────────────────────────────────────────────────
# ML-BASED CLV PREDICTOR (Gradient Boosting Regressor)
# ──────────────────────────────────────────────────────────────────────────────

class CLVPredictor:
    """
    Gradient Boosting Regressor trained to predict 12-month future revenue.

    Strategy:
      - Split customer history at midpoint
      - Use first-half features to predict second-half revenue
      - This avoids data leakage and tests genuine out-of-time prediction
    """

    def __init__(self):
        self.model   = None
        self.scaler  = StandardScaler()
        self.trained = False
        self.cv_scores = None
        self.feature_importance = None
        self.mae = None
        self.r2  = None

    def build_oot_dataset(self, df_tx: pd.DataFrame) -> pd.DataFrame:
        """
        Out-of-time (OOT) split:
          - Observation period: first half of each customer's history
          - Label period:       second half revenue
        """
        from retainiq.analytics.features import _composite_score, _compute_revenue_trend

        records = []
        for cid, g in df_tx.groupby('Customer ID'):
            g = g.sort_values('InvoiceDate')
            if len(g) < 2:
                continue
            mid = g['InvoiceDate'].quantile(0.5, interpolation='nearest')
            obs = g[g['InvoiceDate'] <= mid]
            fut = g[g['InvoiceDate'] > mid]
            if len(obs) == 0 or len(fut) == 0:
                continue

            snap_obs = obs['InvoiceDate'].max() + pd.Timedelta(days=1)
            recency  = (snap_obs - obs['InvoiceDate'].max()).days
            tenure   = (obs['InvoiceDate'].max() - obs['InvoiceDate'].min()).days + 1
            freq     = obs['Invoice'].nunique()
            monetary = obs['Revenue'].sum()
            aov      = monetary / max(freq, 1)
            velocity = freq / max(tenure / 30, 1)
            uniq_p   = obs['StockCode'].nunique()
            prod_div = uniq_p / max(len(obs), 1)

            fut_revenue = fut['Revenue'].sum()

            records.append({
                'Customer ID':    cid,
                'recency':        recency,
                'frequency':      freq,
                'monetary':       monetary,
                'tenure':         tenure,
                'aov':            aov,
                'velocity':       velocity,
                'basket_size':    obs['Quantity'].sum() / max(freq, 1),
                'product_diversity': prod_div,
                'rev_trend_slope': 0.0,   # simplified for OOT
                'freq_trend_slope': 0.0,
                'dormancy_score': min(recency / 180.0, 1.0),
                'engagement_score': 0.5,  # placeholder
                'loyalty_score':    0.5,
                'category_diversity': prod_div,
                'future_revenue': fut_revenue,
            })

        return pd.DataFrame(records)

    def train(self, df_tx: pd.DataFrame):
        """Train CLV predictor using out-of-time validation."""
        oot = self.build_oot_dataset(df_tx)
        if len(oot) < 50:
            self.trained = False
            return self

        available_features = [f for f in CLV_FEATURES if f in oot.columns]
        X = oot[available_features].fillna(0).values
        y = np.log1p(oot['future_revenue'].values)  # log-transform for better fit

        X_scaled = self.scaler.fit_transform(X)

        self.model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=42,
        )

        # 5-fold CV
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        self.cv_scores = cross_val_score(self.model, X_scaled, y, cv=kf, scoring='r2')

        self.model.fit(X_scaled, y)
        y_pred = self.model.predict(X_scaled)

        self.mae = mean_absolute_error(np.expm1(y), np.expm1(y_pred))
        self.r2  = r2_score(y, y_pred)
        self.feature_importance = dict(zip(available_features, self.model.feature_importances_))
        self.trained_features = available_features
        self.trained = True
        return self

    def predict(self, cust_df: pd.DataFrame) -> np.ndarray:
        """Predict 12-month future CLV for all customers."""
        if not self.trained:
            return predict_clv_parametric(cust_df).values

        available_features = [f for f in self.trained_features if f in cust_df.columns]
        X = cust_df[available_features].fillna(0).values
        X_scaled = self.scaler.transform(X)
        return np.expm1(self.model.predict(X_scaled)).clip(min=0)


# ──────────────────────────────────────────────────────────────────────────────
# CLV SEGMENTATION
# ──────────────────────────────────────────────────────────────────────────────

def segment_by_clv(predicted_clv: pd.Series) -> pd.Series:
    """
    Assign CLV segments:
      - Elite:     top 10% predicted CLV
      - High:      10-25%
      - Medium:    25-60%
      - Developing:60-85%
      - Entry:     bottom 15%
    """
    p10 = predicted_clv.quantile(0.90)
    p25 = predicted_clv.quantile(0.75)
    p60 = predicted_clv.quantile(0.40)
    p85 = predicted_clv.quantile(0.15)

    return pd.cut(
        predicted_clv,
        bins=[-np.inf, p85, p60, p25, p10, np.inf],
        labels=['Entry', 'Developing', 'Medium', 'High', 'Elite']
    )


def compute_clv_metrics(cust_df: pd.DataFrame) -> dict:
    """Aggregate CLV metrics for reporting."""
    return {
        'total_actual_clv':       cust_df['actual_clv'].sum(),
        'total_predicted_clv':    cust_df['predicted_clv_12m'].sum(),
        'median_actual_clv':      cust_df['actual_clv'].median(),
        'median_predicted_clv':   cust_df['predicted_clv_12m'].median(),
        'clv_at_risk':            cust_df.loc[cust_df['churn'] == 1, 'predicted_clv_12m'].sum(),
        'clv_concentration_top10': (
            cust_df.nlargest(int(len(cust_df) * 0.1), 'predicted_clv_12m')['predicted_clv_12m'].sum()
            / cust_df['predicted_clv_12m'].sum()
            if cust_df['predicted_clv_12m'].sum() > 0 else 0
        ),
    }
