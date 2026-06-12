"""
RetainIQ · Churn Prediction + Uplift Modeling (Phase 1 fixes + Phase 5)

Phase 1 fixes:
  - SMOTE applied only to training data (not before split)
  - No data leakage: scaler fit only on training set
  - Proper cross-validation with stratification
  - Feature importance from model, not SHAP (SHAP unavailable)

Phase 5:
  - Uplift modeling via T-learner approach (two separate models)
  - Outputs: churn probability, intervention responsiveness, expected gain
  - Targeting quadrant: High Churn × High Uplift
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_recall_curve,
                              average_precision_score)
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# FEATURE SETS
# ──────────────────────────────────────────────────────────────────────────────
CHURN_FEATURES = [
    'recency', 'frequency', 'monetary', 'tenure', 'aov',
    'total_qty', 'unique_products', 'velocity', 'basket_size',
    'product_diversity', 'repeat_ratio', 'arpu_monthly',
    'engagement_score', 'loyalty_score', 'dormancy_score',
    'rev_trend_slope', 'freq_trend_slope', 'spend_trend',
    'category_diversity', 'basket_growth_rate', 'purchase_interval',
]


# ──────────────────────────────────────────────────────────────────────────────
# SMOTE IMPLEMENTATION (no imbalanced-learn required)
# ──────────────────────────────────────────────────────────────────────────────

def smote_oversample(X: np.ndarray, y: np.ndarray,
                     k: int = 5, random_state: int = 42) -> tuple:
    """
    Pure-numpy SMOTE implementation.
    Oversamples minority class to match majority class count.
    """
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)

    if len(classes) != 2:
        return X, y

    minority_class = classes[np.argmin(counts)]
    majority_class = classes[np.argmax(counts)]

    X_min = X[y == minority_class]
    X_maj = X[y == majority_class]

    n_to_generate = len(X_maj) - len(X_min)
    if n_to_generate <= 0:
        return X, y

    # K-nearest neighbours in minority class
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X_min)), metric='euclidean')
    nn.fit(X_min)
    _, indices = nn.kneighbors(X_min)

    # Generate synthetic samples
    synthetic = []
    for _ in range(n_to_generate):
        idx = rng.integers(0, len(X_min))
        nn_idx = indices[idx, rng.integers(1, indices.shape[1])]
        alpha = rng.random()
        synthetic.append(X_min[idx] + alpha * (X_min[nn_idx] - X_min[idx]))

    synthetic = np.array(synthetic)
    X_res = np.vstack([X, synthetic])
    y_res = np.concatenate([y, np.full(n_to_generate, minority_class)])

    # Shuffle
    perm = rng.permutation(len(X_res))
    return X_res[perm], y_res[perm]


# ──────────────────────────────────────────────────────────────────────────────
# CHURN MODEL
# ──────────────────────────────────────────────────────────────────────────────

class ChurnModel:
    """XGBoost-equivalent churn classifier using Gradient Boosting."""

    def __init__(self):
        self.model   = None
        self.scaler  = StandardScaler()
        self.trained = False
        self.results  = {}

    def train(self, cust_df: pd.DataFrame) -> dict:
        """
        Train churn model with:
          - SMOTE only on training fold (no leakage)
          - Scaler fit only on training data
          - 5-fold stratified CV
        """
        features = [f for f in CHURN_FEATURES if f in cust_df.columns]
        X = cust_df[features].fillna(0)
        y = cust_df['churn'].values

        # ── Split BEFORE any preprocessing ──────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        # ── Scale on training only ───────────────────────────────────────────
        X_tr_s = self.scaler.fit_transform(X_train)
        X_te_s = self.scaler.transform(X_test)

        # ── SMOTE on training only ───────────────────────────────────────────
        X_res, y_res = smote_oversample(X_tr_s, y_train, random_state=42)

        # ── Model ─────────────────────────────────────────────────────────────
        self.model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=10,
            max_features=0.8,
            random_state=42,
        )
        self.model.fit(X_res, y_res)

        # ── CV on resampled training data ─────────────────────────────────────
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_res, y_res, cv=cv, scoring='roc_auc')

        # ── Test evaluation ──────────────────────────────────────────────────
        y_pred  = self.model.predict(X_te_s)
        y_proba = self.model.predict_proba(X_te_s)[:, 1]
        auc     = roc_auc_score(y_test, y_proba)
        ap      = average_precision_score(y_test, y_proba)
        report  = classification_report(y_test, y_pred, output_dict=True)
        cm      = confusion_matrix(y_test, y_pred)
        fpr, tpr, roc_thr = roc_curve(y_test, y_proba)
        prec, rec, pr_thr = precision_recall_curve(y_test, y_proba)

        # ── All predictions ──────────────────────────────────────────────────
        X_all_s = self.scaler.transform(X.fillna(0))
        all_preds = self.model.predict_proba(X_all_s)[:, 1]

        # ── Feature importance ───────────────────────────────────────────────
        fi = dict(zip(features, self.model.feature_importances_))

        self.trained = True
        self.trained_features = features

        self.results = {
            'model':        self.model,
            'scaler':       self.scaler,
            'X_test':       X_test,
            'X_test_s':     X_te_s,
            'y_test':       y_test,
            'y_pred':       y_pred,
            'y_proba':      y_proba,
            'auc':          auc,
            'avg_precision':ap,
            'report':       report,
            'cm':           cm,
            'cv_scores':    cv_scores,
            'fpr':          fpr,
            'tpr':          tpr,
            'prec':         prec,
            'rec':          rec,
            'all_preds':    all_preds,
            'feature_importance': fi,
            'features':     features,
        }
        return self.results

    def predict_proba(self, cust_df: pd.DataFrame) -> np.ndarray:
        features = [f for f in self.trained_features if f in cust_df.columns]
        X_scaled = self.scaler.transform(cust_df[features].fillna(0))
        return self.model.predict_proba(X_scaled)[:, 1]


# ──────────────────────────────────────────────────────────────────────────────
# PHASE 5: UPLIFT MODELING (T-Learner)
# ──────────────────────────────────────────────────────────────────────────────

class UpliftModel:
    """
    T-Learner Uplift Model.

    Estimates Conditional Average Treatment Effect (CATE):
      CATE = P(retained | treatment) - P(retained | no treatment)

    Since we don't have actual A/B test data, we simulate treatment assignment
    based on historical engagement patterns (customers with moderate churn risk
    who historically re-engaged are treated as "treatment group").

    In production: replace with actual randomised control trial data.
    """

    def __init__(self):
        self.m1 = GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                              learning_rate=0.1, random_state=42)
        self.m0 = GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                              learning_rate=0.1, random_state=42)
        self.scaler  = StandardScaler()
        self.trained = False

    def _simulate_treatment(self, cust_df: pd.DataFrame) -> np.ndarray:
        """
        Simulate treatment assignment:
        Customers with engagement_score > 0.4 AND churn_prob > 0.3
        are labeled as "would respond to treatment" (treatment = 1).
        This approximates who was contacted in a past campaign.
        """
        t = (
            (cust_df['engagement_score'] > 0.4) &
            (cust_df['pred_churn_prob'] > 0.3)
        ).astype(int).values
        # Inject some noise to simulate imperfect targeting
        rng = np.random.default_rng(42)
        noise = rng.random(len(t)) < 0.15
        t = np.where(noise, 1 - t, t)
        return t

    def train(self, cust_df: pd.DataFrame):
        features = [f for f in CHURN_FEATURES if f in cust_df.columns]
        X = cust_df[features].fillna(0)
        y = 1 - cust_df['churn'].values   # 1 = retained, 0 = churned
        t = self._simulate_treatment(cust_df)

        X_scaled = self.scaler.fit_transform(X)

        X1 = X_scaled[t == 1];  y1 = y[t == 1]
        X0 = X_scaled[t == 0];  y0 = y[t == 0]

        if len(X1) > 20 and len(X0) > 20:
            self.m1.fit(X1, y1)
            self.m0.fit(X0, y0)
            self.trained = True
            self.trained_features = features

        return self

    def predict_uplift(self, cust_df: pd.DataFrame) -> np.ndarray:
        """
        Returns CATE (uplift): probability of retention gain from intervention.
        Range: [-1, 1]. Positive = intervention helps.
        """
        if not self.trained:
            # Fallback: use engagement score as proxy uplift
            return (cust_df['engagement_score'].fillna(0.5) - 0.3).clip(-1, 1).values

        features = [f for f in self.trained_features if f in cust_df.columns]
        X_scaled = self.scaler.transform(cust_df[features].fillna(0))

        p1 = self.m1.predict_proba(X_scaled)[:, 1]  # P(retained | treated)
        p0 = self.m0.predict_proba(X_scaled)[:, 1]  # P(retained | not treated)
        return p1 - p0


def compute_targeting_quadrant(cust_df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign targeting quadrant based on churn risk and uplift:
      Q1 (High Churn, High Uplift)  → Priority Targets
      Q2 (High Churn, Low Uplift)   → Deprioritise (unlikely to respond)
      Q3 (Low Churn,  High Uplift)  → Loyalty Investments (proactive)
      Q4 (Low Churn,  Low Uplift)   → Maintain (low intervention needed)
    """
    df = cust_df.copy()
    churn_med  = df['pred_churn_prob'].median()
    uplift_med = df['uplift_score'].median()

    conditions = [
        (df['pred_churn_prob'] >= churn_med) & (df['uplift_score'] >= uplift_med),
        (df['pred_churn_prob'] >= churn_med) & (df['uplift_score'] < uplift_med),
        (df['pred_churn_prob'] <  churn_med) & (df['uplift_score'] >= uplift_med),
        (df['pred_churn_prob'] <  churn_med) & (df['uplift_score'] < uplift_med),
    ]
    labels = [
        '🎯 Priority Target',
        '⚠️ Low Responder',
        '🏆 Loyalty Investment',
        '✅ Maintain',
    ]
    df['targeting_quadrant'] = np.select(conditions, labels, default='✅ Maintain')
    return df
