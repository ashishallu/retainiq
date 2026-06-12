"""
RetainIQ · AI-Powered Customer Retention & Loyalty Intelligence Platform
========================================================================
Portfolio-quality, production-grade implementation.

Phases:
  1  – Bug-fixed preprocessing & data quality
  2  – Advanced customer analytics (25+ features)
  3  – ML CLV prediction (GBM regressor, OOT validation)
  4  – Behavioral segmentation (DBSCAN personas)
  5  – Uplift modeling (T-learner CATE)
  6  – Collaborative filtering recommendation engine
  7  – AI Retention Copilot (Anthropic API)
  8  – MLOps experiment tracking & model registry
  9  – Executive dashboards (cohort, forecast, ROI)
  10 – Resume-quality documentation & architecture
"""

import sys
import os

# Fix imports: works whether you run from inside retainiq/ or from its parent
_HERE   = os.path.dirname(os.path.abspath(__file__))   # .../retainiq
_PARENT = os.path.dirname(_HERE)                        # one level up
for _p in (_PARENT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st
import pandas as pd
import numpy as np
import asyncio
import warnings
warnings.filterwarnings('ignore')

# ── RetainIQ modules ──────────────────────────────────────────────────────────
from retainiq.analytics.features    import load_transactions, engineer_features
from retainiq.models.churn          import ChurnModel, UpliftModel, compute_targeting_quadrant
from retainiq.models.clv            import CLVPredictor, segment_by_clv, compute_clv_metrics
from retainiq.segmentation.personas import (reduce_dimensions, cluster_customers_kmeans,
                                             assign_personas, compute_segment_analytics)
from retainiq.recommendation.engine import RecommendationEngine, batch_recommend
from retainiq.copilot.analyst       import generate_customer_report_async, _fallback_report
from retainiq.mlops.tracker         import ExperimentTracker, ModelRegistry, log_churn_model, log_clv_model
from retainiq.analytics.executive   import (
    compute_revenue_at_risk, compute_customer_equity,
    compute_cohort_retention, compute_retention_curve,
    forecast_revenue, compute_retention_roi, compute_segment_profitability
)

# ── Plotly ─────────────────────────────────────────────────────────────────────
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    st.error("Plotly not installed. Install with: pip install plotly")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="RetainIQ · AI Customer Intelligence",
    page_icon="🔁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS (preserved from original + enhancements)
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{--bg:#0d1117;--surface:#161b22;--surface2:#1c2333;--border:#30363d;--accent:#7c3aed;--accent2:#06b6d4;--accent3:#10b981;--warn:#f59e0b;--danger:#ef4444;--text:#e6edf3;--muted:#8b949e;}
html,body,[class*="css"]{font-family:'Inter',sans-serif;background-color:var(--bg)!important;color:var(--text)!important;}
.stApp{background-color:var(--bg);}
section[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}
section[data-testid="stSidebar"] *{color:var(--text)!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface);border-radius:12px;padding:4px;gap:4px;border:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:var(--muted)!important;border-radius:8px!important;font-family:'Space Grotesk',sans-serif;font-weight:500;font-size:12px;padding:8px 14px!important;border:none!important;}
.stTabs [aria-selected="true"]{background:var(--accent)!important;color:#fff!important;}
.stTabs [data-baseweb="tab-panel"]{padding-top:20px;}
.metric-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:20px 24px;position:relative;overflow:hidden;}
.metric-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:linear-gradient(90deg,var(--accent),var(--accent2));}
.metric-label{font-size:11px;text-transform:uppercase;letter-spacing:1px;color:var(--muted);font-weight:600;margin-bottom:8px;}
.metric-value{font-family:'Space Grotesk',sans-serif;font-size:28px;font-weight:700;color:var(--text);line-height:1;}
.metric-delta{font-size:12px;margin-top:6px;color:var(--accent3);}
.section-header{font-family:'Space Grotesk',sans-serif;font-size:18px;font-weight:600;color:var(--text);margin:0 0 16px 0;padding-bottom:10px;border-bottom:1px solid var(--border);}
.section-sub{font-size:13px;color:var(--muted);margin-top:-10px;margin-bottom:16px;}
.insight-card{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:14px 18px;margin-bottom:10px;border-left:3px solid var(--accent);}
.insight-card.warn{border-left-color:var(--warn);}
.insight-card.good{border-left-color:var(--accent3);}
.insight-card.info{border-left-color:var(--accent2);}
.insight-title{font-weight:600;font-size:13px;color:var(--text);}
.insight-body{font-size:12px;color:var(--muted);margin-top:4px;}
.hero-banner{background:linear-gradient(135deg,#1a0533 0%,#0d1b2a 50%,#0a1628 100%);border:1px solid var(--border);border-radius:16px;padding:36px 40px;margin-bottom:28px;position:relative;overflow:hidden;}
.hero-banner::after{content:'';position:absolute;top:-50%;right:-10%;width:400px;height:400px;background:radial-gradient(circle,rgba(124,58,237,0.15) 0%,transparent 70%);pointer-events:none;}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:28px;font-weight:700;background:linear-gradient(90deg,#e2d9f3,#7c3aed,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin:0 0 8px;}
.hero-sub{color:var(--muted);font-size:14px;max-width:700px;line-height:1.6;}
.hero-pills{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px;}
.hero-pill{background:rgba(124,58,237,0.15);border:1px solid rgba(124,58,237,0.35);border-radius:20px;padding:4px 14px;font-size:11px;color:#a78bfa;font-weight:500;}
.stButton>button{background:var(--accent)!important;color:white!important;border:none!important;border-radius:8px!important;font-family:'Space Grotesk',sans-serif!important;font-weight:600!important;padding:8px 22px!important;}
[data-baseweb="select"]>div{background:var(--surface2)!important;border-color:var(--border)!important;color:var(--text)!important;}
.report-card{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:20px 24px;margin-bottom:16px;}
.report-section-title{font-family:'Space Grotesk',sans-serif;font-size:14px;font-weight:600;color:var(--accent2);margin-bottom:10px;text-transform:uppercase;letter-spacing:0.5px;}
::-webkit-scrollbar{width:6px;height:6px;}::-webkit-scrollbar-track{background:var(--surface);}::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PLOT THEME
# ══════════════════════════════════════════════════════════════════════════════

PT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(22,27,34,0.9)',
    font=dict(family='Inter', color='#8b949e', size=12),
    title_font=dict(family='Space Grotesk', color='#e6edf3', size=15),
    xaxis=dict(gridcolor='#30363d', linecolor='#30363d', zerolinecolor='#30363d'),
    yaxis=dict(gridcolor='#30363d', linecolor='#30363d', zerolinecolor='#30363d'),
    colorway=['#7c3aed','#06b6d4','#10b981','#f59e0b','#ef4444','#8b5cf6','#0ea5e9'],
    legend=dict(bgcolor='rgba(22,27,34,0.8)', bordercolor='#30363d', borderwidth=1),
    margin=dict(l=40, r=20, t=50, b=40),
)

def apply_theme(fig):
    fig.update_layout(**PT)
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def kpi(label, value, delta=None, color='var(--accent)'):
    delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ''
    return f"""<div class="metric-card"><div class="metric-label">{label}</div>
<div class="metric-value" style="color:{color}">{value}</div>{delta_html}</div>"""

def insight(title, body, kind=''):
    return f"""<div class="insight-card {kind}"><div class="insight-title">{title}</div>
<div class="insight-body">{body}</div></div>"""

TIER_COLORS = {'Platinum':'#7c3aed','Gold':'#f59e0b','Silver':'#94a3b8','Bronze':'#ea580c'}

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='padding:16px 0 8px;font-family:Space Grotesk;font-size:20px;font-weight:700;color:#e6edf3;'>
    🔁 RetainIQ</div>
    <div style='font-size:11px;color:#8b949e;margin-bottom:20px;'>AI Customer Intelligence · v2.0</div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload Online Retail II CSV", type=['csv'],
        help="Columns: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country"
    )
    st.divider()

    churn_days    = st.slider("Churn threshold (days inactive)", 30, 180, 90, 10)
    n_clusters    = st.slider("Segments (K)", 5, 10, 7)
    churn_thresh  = st.slider("Risk score threshold", 0.3, 0.8, 0.5, 0.05)
    use_tsne      = st.checkbox("Use t-SNE for visualisation (slower)", value=False)
    st.divider()

    tier_filter = st.multiselect("Filter by Tier",
        ['Platinum','Gold','Silver','Bronze'],
        default=['Platinum','Gold','Silver','Bronze'])
    st.divider()

    st.markdown("""
    <div style='font-size:11px;color:#8b949e;line-height:2.0;'>
    <b style='color:#e6edf3'>Churn</b> · GBM + SMOTE (sklearn)<br>
    <b style='color:#e6edf3'>CLV</b> · GBM Regressor (OOT split)<br>
    <b style='color:#e6edf3'>Segmentation</b> · DBSCAN Personas<br>
    <b style='color:#e6edf3'>Uplift</b> · T-Learner CATE<br>
    <b style='color:#e6edf3'>Recs</b> · SVD Collaborative Filtering<br>
    <b style='color:#e6edf3'>Copilot</b> · Anthropic Claude API<br>
    <b style='color:#e6edf3'>MLOps</b> · Experiment Tracker + Registry
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

# ── Resolve data file ─────────────────────────────────────────────────────────
# Priority order:
#   1. File dropped into  retainiq/data/  folder  (recommended — no browser upload)
#   2. Browser sidebar upload (fallback)

PROJECT_ROOT  = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER   = os.path.join(PROJECT_ROOT, 'data')

# Accepted file names inside the data/ folder (checked in order)
_AUTO_PATHS = [
    os.path.join(DATA_FOLDER,   'online_retail_II.csv'),
    os.path.join(DATA_FOLDER,   'online_retail_ii.csv'),
    os.path.join(DATA_FOLDER,   'Online Retail.csv'),
    os.path.join(DATA_FOLDER,   'data.csv'),
    '/home/claude/online_retail_II.csv',   # legacy location
]

DATA_PATH  = None
DATA_SOURCE = None

# 1 — check data/ folder
for p in _AUTO_PATHS:
    if os.path.exists(p):
        DATA_PATH   = p
        DATA_SOURCE = f"📁 Auto-loaded from `retainiq/data/{os.path.basename(p)}`"
        break

# 2 — sidebar upload overrides folder file
if uploaded is not None:
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp:
        tmp.write(uploaded.read())
        DATA_PATH   = tmp.name
        DATA_SOURCE = f"📤 Uploaded via sidebar: `{uploaded.name}`"

if DATA_PATH is None:
    # Show a clear "drop your file here" message
    st.markdown("""
    <div style="background:#1c2333;border:2px dashed #30363d;border-radius:16px;
         padding:48px 40px;text-align:center;margin:40px 0;">
      <div style="font-size:48px;margin-bottom:16px;">📂</div>
      <div style="font-family:Space Grotesk;font-size:22px;font-weight:700;color:#e6edf3;margin-bottom:12px;">
        Drop your dataset in the data folder
      </div>
      <div style="font-size:14px;color:#8b949e;line-height:1.8;max-width:500px;margin:0 auto;">
        Copy your <b style="color:#e6edf3;">Online Retail II CSV</b> file into:<br>
        <code style="background:#0d1117;padding:6px 14px;border-radius:6px;font-size:13px;
              color:#7c3aed;border:1px solid #30363d;display:inline-block;margin:10px 0;">
          retainiq/data/online_retail_II.csv
        </code><br>
        Then refresh this page — no browser upload needed.
      </div>
      <div style="margin-top:24px;font-size:12px;color:#8b949e;">
        Or use the <b>sidebar uploader</b> as a fallback ↑
      </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📋 Required CSV columns"):
        st.markdown("""
| Column | Type | Example |
|---|---|---|
| `Invoice` | str | 489434 |
| `StockCode` | str | 85048 |
| `Description` | str | 15CM CHRISTMAS GLASS BALL 20 LIGHTS |
| `Quantity` | int | 12 |
| `InvoiceDate` | datetime | 2009-12-01 07:45:00 |
| `Price` | float | 6.95 |
| `Customer ID` | str | 13085 |
| `Country` | str | United Kingdom |

Download from: https://archive.ics.uci.edu/ml/datasets/Online+Retail+II
        """)
    st.stop()

# Show which source is active (compact, in sidebar)
with st.sidebar:
    st.markdown(f"""
    <div style="background:rgba(16,185,129,0.1);border:1px solid #10b981;border-radius:8px;
         padding:10px 14px;font-size:11px;color:#6ee7b7;margin-bottom:8px;">
    {DATA_SOURCE}
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE (cached)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False, ttl=3600)
def run_pipeline(data_path: str, _churn_days: int):
    """Full data pipeline: load → features → models → segmentation."""
    # Phase 1+2: Load and engineer
    tx_df, quality = load_transactions(data_path)
    cust_df, snapshot = engineer_features(tx_df, churn_days=_churn_days)
    return cust_df, tx_df, quality, snapshot

@st.cache_resource(show_spinner=False)
def run_models(data_path: str, _churn_days: int):
    """Train all models (cached as resource to avoid retraining)."""
    tx_df, quality = load_transactions(data_path)
    cust_df, snapshot = engineer_features(tx_df, churn_days=_churn_days)

    # Phase 3: CLV Model
    clv_predictor = CLVPredictor()
    clv_predictor.train(tx_df)
    if clv_predictor.trained:
        cust_df['predicted_clv_12m'] = clv_predictor.predict(cust_df)
    cust_df['clv_segment'] = segment_by_clv(cust_df['predicted_clv_12m']).astype(str)

    # Phase 1: Churn Model
    churn_model = ChurnModel()
    churn_results = churn_model.train(cust_df)
    cust_df['pred_churn_prob'] = churn_results['all_preds']

    # Phase 5: Uplift Model
    uplift_model = UpliftModel()
    uplift_model.train(cust_df)
    cust_df['uplift_score'] = uplift_model.predict_uplift(cust_df)
    cust_df = compute_targeting_quadrant(cust_df)

    # Phase 4: Segmentation
    labels = cluster_customers_kmeans(cust_df, k=7)
    cust_df, seg_stats, persona_map = assign_personas(cust_df, labels)
    seg_analytics = compute_segment_analytics(cust_df)

    # Phase 6: Recommendation Engine
    rec_engine = RecommendationEngine(n_factors=50)
    rec_engine.fit(tx_df, max_items=1500)

    # Phase 8: MLOps logging
    tracker  = ExperimentTracker('retainiq_v2')
    registry = ModelRegistry()
    churn_run, churn_ver = log_churn_model(churn_results, _churn_days, len(cust_df), tracker, registry)
    if clv_predictor.trained:
        clv_run, clv_ver = log_clv_model(clv_predictor, tracker, registry)

    return {
        'cust_df':       cust_df,
        'tx_df':         tx_df,
        'quality':       quality,
        'churn_results': churn_results,
        'clv_predictor': clv_predictor,
        'uplift_model':  uplift_model,
        'seg_analytics': seg_analytics,
        'rec_engine':    rec_engine,
        'tracker':       tracker,
        'registry':      registry,
    }

# ── Run pipeline ───────────────────────────────────────────────────────────────
with st.spinner("🔄 Loading & engineering features…"):
    try:
        pipeline = run_models(DATA_PATH, churn_days)
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        import traceback; st.code(traceback.format_exc())
        st.stop()

cust_df       = pipeline['cust_df']
tx_df         = pipeline['tx_df']
quality       = pipeline['quality']
churn_results = pipeline['churn_results']
clv_predictor = pipeline['clv_predictor']
seg_analytics = pipeline['seg_analytics']
rec_engine    = pipeline['rec_engine']
tracker       = pipeline['tracker']
registry      = pipeline['registry']

# ── Dimensionality reduction for visualisation ────────────────────────────────
@st.cache_data(show_spinner=False)
def get_embeddings(_cust_df, use_tsne: bool):
    method = 'tsne' if use_tsne and len(_cust_df) <= 3000 else 'pca'
    coords = reduce_dimensions(_cust_df, method=method)
    return coords

with st.spinner("🗺️ Computing 2D embeddings…"):
    coords = get_embeddings(cust_df, use_tsne)
    cust_df = cust_df.copy()
    cust_df['viz_x'] = coords[:, 0]
    cust_df['viz_y'] = coords[:, 1]

# ── Apply tier filter ──────────────────────────────────────────────────────────
df = cust_df[cust_df['loyalty_tier'].isin(tier_filter)].copy()

# ══════════════════════════════════════════════════════════════════════════════
# HERO BANNER
# ══════════════════════════════════════════════════════════════════════════════

auc_str  = f"{churn_results['auc']:.3f}"
clv_r2   = f"{clv_predictor.r2:.3f}" if clv_predictor.trained and clv_predictor.r2 else "N/A"

st.markdown(f"""
<div class="hero-banner">
  <div class="hero-title">AI-Powered Customer Retention & Loyalty Intelligence</div>
  <div class="hero-sub">Production-grade platform: GBM churn prediction · T-learner uplift modeling ·
  CLV forecasting · Collaborative filtering · AI analyst copilot · MLOps experiment tracking
  — powered by real Online Retail II transaction data</div>
  <div class="hero-pills">
    <span class="hero-pill">🤖 GBM Churn · AUC {auc_str}</span>
    <span class="hero-pill">📈 CLV Regressor · R² {clv_r2}</span>
    <span class="hero-pill">📦 {quality['n_raw']:,} transactions</span>
    <span class="hero-pill">👥 {len(cust_df):,} customers</span>
    <span class="hero-pill">🎯 T-Learner Uplift</span>
    <span class="hero-pill">🔬 SVD Recs Engine</span>
    <span class="hero-pill">🤖 AI Copilot</span>
    <span class="hero-pill">⚗️ MLOps Tracker</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Top KPIs ──────────────────────────────────────────────────────────────────
churn_rate = df['churn'].mean()
at_risk    = (df['pred_churn_prob'] >= churn_thresh).sum()
med_clv    = df['predicted_clv_12m'].median()
med_aov    = df['aov'].median()
equity     = df['predicted_clv_12m'].sum()
rev_risk   = (df['predicted_clv_12m'] * df['pred_churn_prob']).sum()

c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1: st.markdown(kpi("Churn Rate",       f"{churn_rate:.1%}", f">{churn_days}d inactive"), unsafe_allow_html=True)
with c2: st.markdown(kpi("At-Risk",          f"{at_risk:,}",     f">{churn_thresh:.0%} score", '#f59e0b'), unsafe_allow_html=True)
with c3: st.markdown(kpi("Median CLV (12m)", f"£{med_clv:,.0f}", "predicted",   '#10b981'), unsafe_allow_html=True)
with c4: st.markdown(kpi("Median AOV",       f"£{med_aov:,.2f}", "per invoice", '#06b6d4'), unsafe_allow_html=True)
with c5: st.markdown(kpi("Customer Equity",  f"£{equity/1e6:.1f}M", "total fwd CLV", '#7c3aed'), unsafe_allow_html=True)
with c6: st.markdown(kpi("Revenue at Risk",  f"£{rev_risk/1e3:.0f}K", "CLV × churn prob", '#ef4444'), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════

tabs = st.tabs([
    "📊 Overview",
    "🤖 Churn Model",
    "📈 CLV Prediction",
    "🗂️ Segmentation",
    "🎯 Uplift & Targeting",
    "🛍️ Recommendations",
    "🤖 AI Copilot",
    "⚗️ MLOps",
    "📉 Executive Analytics",
    "🏆 Loyalty Engine",
    "💡 Interventions",
])

tab_overview, tab_churn, tab_clv, tab_seg, tab_uplift, tab_recs, tab_copilot, tab_mlops, tab_exec, tab_loyalty, tab_interventions = tabs

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 · OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

with tab_overview:
    st.markdown('<div class="section-header">Customer Portfolio Overview</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.histogram(df, x='recency', color='loyalty_tier',
            title='Recency Distribution by Loyalty Tier', nbins=50,
            barmode='overlay', opacity=0.75, color_discrete_map=TIER_COLORS)
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col_b:
        tier_churn = df.groupby('loyalty_tier', observed=True)['churn'].agg(['mean','count']).reset_index()
        tier_churn.columns = ['Tier','Churn Rate','Count']
        fig = px.bar(tier_churn, x='Tier', y='Churn Rate', color='Churn Rate',
            title='Churn Rate by Loyalty Tier',
            color_continuous_scale=['#10b981','#f59e0b','#ef4444'],
            text=tier_churn['Churn Rate'].map('{:.1%}'.format))
        fig.update_traces(textposition='outside'); apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        fig = px.scatter(df.sample(min(800, len(df)), random_state=42),
            x='frequency', y='monetary', color='loyalty_tier',
            size='predicted_clv_12m', size_max=16, opacity=0.7,
            title='Frequency vs Revenue (size = predicted CLV)',
            color_discrete_map=TIER_COLORS)
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col_d:
        monthly = tx_df.copy()
        monthly['YM'] = monthly['InvoiceDate'].dt.to_period('M').dt.to_timestamp()
        monthly_rev = monthly.groupby('YM')['Revenue'].sum().reset_index()
        monthly_rev.columns = ['Month','Revenue']
        fig = px.area(monthly_rev, x='Month', y='Revenue', title='Monthly Revenue Trend',
            color_discrete_sequence=['#7c3aed'])
        fig.update_traces(fill='tozeroy', fillcolor='rgba(124,58,237,0.15)', line_color='#7c3aed')
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    col_e, col_f = st.columns([2, 1])
    with col_e:
        # Engagement vs Loyalty scatter
        fig = px.scatter(df.sample(min(600, len(df)), random_state=1),
            x='engagement_score', y='loyalty_score',
            color='persona', opacity=0.7, size='predicted_clv_12m', size_max=12,
            title='Engagement vs Loyalty Score (size = predicted CLV)',
            hover_data=['Customer ID','recency','frequency'])
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col_f:
        st.markdown('<div class="section-header" style="margin-top:10px">Data Quality</div>', unsafe_allow_html=True)
        st.markdown(insight("Raw Transactions",  f"{quality['n_raw']:,} rows loaded"), unsafe_allow_html=True)
        st.markdown(insight("After Cleaning",    f"{quality['n_clean']:,} rows ({quality['pct_kept']:.1%} retained)", "good"), unsafe_allow_html=True)
        st.markdown(insight("Removed",           f"{quality['n_removed']:,} rows (nulls, cancels, returns)", "warn"), unsafe_allow_html=True)
        st.markdown(insight("Unique Customers",  f"{quality['n_customers']:,}", "info"), unsafe_allow_html=True)
        st.markdown(insight("Unique Products",   f"{quality['n_products']:,}", "info"), unsafe_allow_html=True)
        tier_dist = df['loyalty_tier'].value_counts()
        for t, cnt in tier_dist.items():
            c = TIER_COLORS.get(str(t), '#7c3aed')
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                 padding:8px 12px;background:var(--surface2);border-radius:8px;margin-bottom:6px;
                 border-left:3px solid {c};">
              <span style="font-size:12px;font-weight:600;color:{c};">{t}</span>
              <span style="font-family:Space Grotesk;font-size:14px;font-weight:600;">{cnt:,}</span>
              <span style="color:var(--muted);font-size:12px;">{cnt/len(df):.1%}</span>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 · CHURN MODEL
# ══════════════════════════════════════════════════════════════════════════════

with tab_churn:
    st.markdown('<div class="section-header">ML Churn Prediction · GBM + SMOTE (Phase 1 fixed)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Bug fixes: SMOTE applied only to training fold · Scaler fit only on train · No data leakage · Stratified CV</div>', unsafe_allow_html=True)

    r = churn_results['report']
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1: st.markdown(kpi("Test AUC-ROC",  f"{churn_results['auc']:.3f}", "held-out 20%"), unsafe_allow_html=True)
    with m2: st.markdown(kpi("CV AUC (mean)", f"{churn_results['cv_scores'].mean():.3f}", f"±{churn_results['cv_scores'].std():.3f}", '#06b6d4'), unsafe_allow_html=True)
    with m3: st.markdown(kpi("Precision",     f"{r['1']['precision']:.3f}", "churn class", '#10b981'), unsafe_allow_html=True)
    with m4: st.markdown(kpi("Recall",        f"{r['1']['recall']:.3f}",    "churn class", '#f59e0b'), unsafe_allow_html=True)
    with m5: st.markdown(kpi("Avg Precision", f"{churn_results['avg_precision']:.3f}", "PR AUC", '#7c3aed'), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        fpr, tpr = churn_results['fpr'], churn_results['tpr']
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
            name=f'GBM (AUC={churn_results["auc"]:.3f})', line=dict(color='#7c3aed', width=2.5)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random',
            line=dict(color='#30363d', dash='dash')))
        fig.update_layout(title='ROC Curve', xaxis_title='FPR', yaxis_title='TPR', **PT)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        prec, rec = churn_results['prec'], churn_results['rec']
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode='lines', name='PR Curve',
            line=dict(color='#06b6d4', width=2.5),
            fill='tozeroy', fillcolor='rgba(6,182,212,0.08)'))
        fig.update_layout(title='Precision–Recall Curve',
            xaxis_title='Recall', yaxis_title='Precision', **PT)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.imshow(churn_results['cm'],
            labels=dict(x='Predicted', y='Actual', color='Count'),
            x=['No Churn','Churn'], y=['No Churn','Churn'],
            color_continuous_scale=['#0d1117','#7c3aed'],
            title='Confusion Matrix', text_auto=True)
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col4:
        cv_s = churn_results['cv_scores']
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=[f'Fold {i+1}' for i in range(len(cv_s))], y=cv_s,
            marker_color=['#7c3aed','#06b6d4','#10b981','#f59e0b','#ef4444'],
            text=[f'{v:.3f}' for v in cv_s], textposition='outside'))
        fig.add_hline(y=cv_s.mean(), line_dash='dot', line_color='#8b949e',
            annotation_text=f'Mean={cv_s.mean():.3f}')
        fig.update_layout(title='5-Fold CV AUC', yaxis_range=[0.5, 1.05], **PT)
        st.plotly_chart(fig, use_container_width=True)

    # Feature Importance
    st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
    fi = churn_results['feature_importance']
    fi_df = pd.DataFrame({'feature': list(fi.keys()), 'importance': list(fi.values())})
    fi_df = fi_df.sort_values('importance', ascending=True)
    fig = go.Figure(go.Bar(
        x=fi_df['importance'],
        y=fi_df['feature'].str.replace('_',' ').str.title(),
        orientation='h',
        marker=dict(color=fi_df['importance'],
            colorscale=[[0,'#1c2333'],[0.5,'#7c3aed'],[1,'#06b6d4']], showscale=False)
    ))
    fig.update_layout(title='GBM Feature Importances', xaxis_title='Importance', **PT)
    st.plotly_chart(fig, use_container_width=True)

    # Risk distribution
    col5, col6 = st.columns([3, 1])
    with col5:
        fig = px.histogram(df, x='pred_churn_prob', color='churn',
            title='Predicted Churn Probability Distribution', nbins=50,
            barmode='overlay', opacity=0.8,
            color_discrete_map={0:'#10b981', 1:'#ef4444'},
            labels={'pred_churn_prob':'Churn Probability','churn':'Actual Label'})
        fig.add_vline(x=churn_thresh, line_dash='dash', line_color='#f59e0b',
            annotation_text=f'Threshold: {churn_thresh}')
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)
    with col6:
        high = (df['pred_churn_prob'] >= churn_thresh).sum()
        med  = ((df['pred_churn_prob'] >= 0.3) & (df['pred_churn_prob'] < churn_thresh)).sum()
        low  = (df['pred_churn_prob'] < 0.3).sum()
        fig = go.Figure(go.Pie(
            labels=['High Risk','Medium Risk','Low Risk'], values=[high, med, low],
            marker_colors=['#ef4444','#f59e0b','#10b981'], hole=0.55))
        fig.update_layout(title='Risk Segmentation', paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(22,27,34,0.9)', font=dict(family='Inter',color='#8b949e',size=12),
            title_font=dict(family='Space Grotesk',color='#e6edf3',size=15), showlegend=True,
            legend=dict(bgcolor='rgba(22,27,34,0.8)',bordercolor='#30363d',borderwidth=1,
                        orientation='h', y=-0.15), margin=dict(l=20,r=20,t=50,b=40))
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 · CLV PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

with tab_clv:
    st.markdown('<div class="section-header">CLV Prediction · GBM Regressor with OOT Validation (Phase 3)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Out-of-time split: first-half features → predict second-half revenue. Replaces heuristic CLV with ML-predicted 12-month value.</div>', unsafe_allow_html=True)

    clv_metrics = compute_clv_metrics(df)
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("Total Predicted CLV", f"£{clv_metrics['total_predicted_clv']/1e6:.1f}M", "12m forecast"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("CLV at Risk",         f"£{clv_metrics['clv_at_risk']/1e3:.0f}K", "from churning customers", '#ef4444'), unsafe_allow_html=True)
    with c3: st.markdown(kpi("Median Predicted CLV",f"£{clv_metrics['median_predicted_clv']:,.0f}", "per customer", '#10b981'), unsafe_allow_html=True)
    with c4: st.markdown(kpi("Top 10% CLV Share",   f"{clv_metrics['clv_concentration_top10']:.0%}", "Pareto concentration", '#f59e0b'), unsafe_allow_html=True)

    if clv_predictor.trained:
        st.markdown(f"""
        <div class="insight-card good" style="margin:16px 0;">
        <div class="insight-title">✅ GBM CLV Model Trained (OOT Validation)</div>
        <div class="insight-body">
        R² = {clv_predictor.r2:.3f} · MAE = £{clv_predictor.mae:,.0f} ·
        CV R² = {clv_predictor.cv_scores.mean():.3f} ± {clv_predictor.cv_scores.std():.3f}
        </div></div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x='predicted_clv_12m', color='loyalty_tier',
            title='Predicted 12-Month CLV Distribution', nbins=60,
            barmode='overlay', opacity=0.75, color_discrete_map=TIER_COLORS,
            log_x=True)
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col2:
        clv_by_seg = df.groupby('clv_segment', observed=True).agg(
            count=('Customer ID','count'),
            avg_clv=('predicted_clv_12m','mean'),
            total_clv=('predicted_clv_12m','sum'),
        ).reset_index()
        fig = px.bar(clv_by_seg, x='clv_segment', y='avg_clv',
            color='clv_segment', title='Average Predicted CLV by Segment',
            text='avg_clv')
        fig.update_traces(texttemplate='£%{text:,.0f}', textposition='outside')
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.scatter(df.sample(min(600, len(df)), random_state=42),
            x='actual_clv', y='predicted_clv_12m', color='loyalty_tier',
            opacity=0.6, title='Actual vs Predicted CLV',
            color_discrete_map=TIER_COLORS, log_x=True, log_y=True)
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col4:
        # Top future customers
        top_future = df.nlargest(15, 'predicted_clv_12m')[
            ['Customer ID','loyalty_tier','predicted_clv_12m','actual_clv','pred_churn_prob','persona']
        ].copy()
        top_future['predicted_clv_12m'] = top_future['predicted_clv_12m'].map('£{:,.0f}'.format)
        top_future['actual_clv']        = top_future['actual_clv'].map('£{:,.0f}'.format)
        top_future['pred_churn_prob']   = top_future['pred_churn_prob'].map('{:.1%}'.format)
        top_future.columns = ['Customer ID','Tier','Predicted CLV (12m)','Actual CLV','Churn Risk','Persona']
        st.markdown('<div class="section-header" style="margin-top:0">Top 15 Future Value Customers</div>', unsafe_allow_html=True)
        st.dataframe(top_future, use_container_width=True, hide_index=True)

    if clv_predictor.trained and clv_predictor.feature_importance:
        st.markdown('<div class="section-header">CLV Model Feature Importance</div>', unsafe_allow_html=True)
        fi = clv_predictor.feature_importance
        fi_df = pd.DataFrame({'feature': list(fi.keys()), 'importance': list(fi.values())}).sort_values('importance')
        fig = go.Figure(go.Bar(
            x=fi_df['importance'],
            y=fi_df['feature'].str.replace('_',' ').str.title(),
            orientation='h',
            marker=dict(color=fi_df['importance'],
                colorscale=[[0,'#1c2333'],[0.5,'#10b981'],[1,'#06b6d4']], showscale=False)
        ))
        fig.update_layout(title='CLV Regressor Feature Importances', **PT)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 · SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

with tab_seg:
    st.markdown('<div class="section-header">Behavioral Segmentation · DBSCAN Personas (Phase 4)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Density-based clustering with automatic persona assignment. Segments ranked by revenue contribution, churn risk, and growth opportunity.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        sample = df.sample(min(2000, len(df)), random_state=42)
        fig = px.scatter(sample, x='viz_x', y='viz_y', color='persona',
            opacity=0.7, title=f'Customer Segments — {"t-SNE" if use_tsne else "PCA"} 2D Projection',
            hover_data=['Customer ID','recency','frequency','monetary','loyalty_tier'])
        fig.update_traces(marker=dict(size=5))
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col2:
        sa = seg_analytics.copy()
        for _, row in sa.iterrows():
            rate_c = '#ef4444' if row['churn_rate'] > 0.4 else '#f59e0b' if row['churn_rate'] > 0.2 else '#10b981'
            opp_c  = '#7c3aed' if row['growth_opportunity'] > 0.6 else '#8b949e'
            st.markdown(f"""
            <div style="background:var(--surface2);border:1px solid var(--border);
                 border-radius:10px;padding:12px 16px;margin-bottom:8px;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                <span style="font-family:Space Grotesk;font-weight:600;color:#e6edf3;font-size:13px;">{row['persona']}</span>
                <span style="color:{rate_c};font-size:11px;font-weight:600;">churn {row['churn_rate']:.0%}</span>
              </div>
              <div style="display:flex;gap:10px;font-size:11px;color:#8b949e;">
                <span>👥 {int(row['count']):,}</span>
                <span>💰 £{row['total_revenue']:,.0f}</span>
                <span>📊 {row['revenue_share']:.1%} rev</span>
                <span style="color:{opp_c};">⬆ {row['growth_opportunity']:.2f} opp</span>
              </div>
            </div>""", unsafe_allow_html=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.bar(sa.sort_values('revenue_share', ascending=False),
            x='persona', y='revenue_share', color='churn_rate',
            title='Revenue Share by Segment',
            color_continuous_scale=['#10b981','#f59e0b','#ef4444'],
            text=sa['revenue_share'].map('{:.1%}'.format))
        fig.update_traces(textposition='outside'); apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.scatter(sa, x='churn_rate', y='growth_opportunity',
            size='count', color='avg_clv', text='persona',
            title='Segment Strategy Matrix: Churn Risk vs Growth Opportunity',
            color_continuous_scale='Viridis')
        fig.update_traces(textposition='top center')
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 · UPLIFT & TARGETING
# ══════════════════════════════════════════════════════════════════════════════

with tab_uplift:
    st.markdown('<div class="section-header">Uplift Modeling · T-Learner CATE (Phase 5)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">T-Learner estimates Conditional Average Treatment Effect (CATE): who will respond to an intervention vs who churns regardless. Avoids wasting budget on "Sure Things" and "Lost Causes".</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(df.sample(min(800, len(df)), random_state=42),
            x='pred_churn_prob', y='uplift_score',
            color='targeting_quadrant', opacity=0.7,
            title='Targeting Matrix: Churn Probability vs Uplift Score',
            hover_data=['Customer ID','loyalty_tier','predicted_clv_12m'])
        fig.add_vline(x=df['pred_churn_prob'].median(), line_dash='dash',
            line_color='#30363d', annotation_text='Churn Median')
        fig.add_hline(y=df['uplift_score'].median(), line_dash='dash',
            line_color='#30363d', annotation_text='Uplift Median')
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col2:
        quad_counts = df['targeting_quadrant'].value_counts().reset_index()
        quad_counts.columns = ['Quadrant','Count']
        q_colors = {
            '🎯 Priority Target':     '#7c3aed',
            '⚠️ Low Responder':       '#ef4444',
            '🏆 Loyalty Investment':  '#10b981',
            '✅ Maintain':            '#06b6d4',
        }
        fig = go.Figure(go.Pie(
            labels=quad_counts['Quadrant'], values=quad_counts['Count'],
            marker_colors=[q_colors.get(q,'#8b949e') for q in quad_counts['Quadrant']],
            hole=0.5))
        fig.update_layout(title='Targeting Quadrant Distribution',
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(22,27,34,0.9)',
            font=dict(family='Inter',color='#8b949e',size=12),
            title_font=dict(family='Space Grotesk',color='#e6edf3',size=15),
            legend=dict(bgcolor='rgba(22,27,34,0.8)',bordercolor='#30363d',borderwidth=1,
                        orientation='h', y=-0.15), margin=dict(l=20,r=20,t=50,b=60))
        st.plotly_chart(fig, use_container_width=True)

    # Priority targets table
    priority = df[df['targeting_quadrant'] == '🎯 Priority Target'].nlargest(20, 'predicted_clv_12m')
    if len(priority) > 0:
        st.markdown('<div class="section-header">Priority Targets: High Churn + High Uplift</div>', unsafe_allow_html=True)
        show = priority[['Customer ID','loyalty_tier','pred_churn_prob','uplift_score',
                          'predicted_clv_12m','persona','country']].copy()
        show['pred_churn_prob']   = show['pred_churn_prob'].map('{:.1%}'.format)
        show['uplift_score']      = show['uplift_score'].map('{:.3f}'.format)
        show['predicted_clv_12m'] = show['predicted_clv_12m'].map('£{:,.0f}'.format)
        show.columns = ['Customer ID','Tier','Churn Risk','Uplift','Predicted CLV','Persona','Country']
        st.dataframe(show, use_container_width=True, hide_index=True)

    # Quadrant strategy cards
    st.markdown('<div class="section-header">Quadrant Strategy</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n = (df['targeting_quadrant'] == '🎯 Priority Target').sum()
        st.markdown(f"""<div class="insight-card warn">
        <div class="insight-title">🎯 Priority Target ({n:,})</div>
        <div class="insight-body">High churn risk + high intervention responsiveness. Win-back campaigns with personalised offers. Highest ROI intervention bucket.</div></div>""", unsafe_allow_html=True)
    with c2:
        n = (df['targeting_quadrant'] == '⚠️ Low Responder').sum()
        st.markdown(f"""<div class="insight-card">
        <div class="insight-title">⚠️ Low Responder ({n:,})</div>
        <div class="insight-body">High churn but unlikely to respond. Minimal spend — low-cost automated touch only. Avoid expensive discounting.</div></div>""", unsafe_allow_html=True)
    with c3:
        n = (df['targeting_quadrant'] == '🏆 Loyalty Investment').sum()
        st.markdown(f"""<div class="insight-card good">
        <div class="insight-title">🏆 Loyalty Investment ({n:,})</div>
        <div class="insight-body">Low churn, high uplift. Proactive loyalty investment — upgrade offers, early access, VIP programme. Protect before at-risk.</div></div>""", unsafe_allow_html=True)
    with c4:
        n = (df['targeting_quadrant'] == '✅ Maintain').sum()
        st.markdown(f"""<div class="insight-card info">
        <div class="insight-title">✅ Maintain ({n:,})</div>
        <div class="insight-body">Healthy, stable customers. Routine engagement. Don't over-invest here — redirect budget to Priority Targets.</div></div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 · RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════

with tab_recs:
    st.markdown('<div class="section-header">Recommendation Engine · SVD Collaborative Filtering (Phase 6)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Truncated SVD matrix factorization on customer-item purchase matrix. Top-5 personalised product recommendations per customer.</div>', unsafe_allow_html=True)

    col_sel, col_out = st.columns([1, 2])
    with col_sel:
        customer_ids = df['Customer ID'].sample(min(50, len(df)), random_state=42).tolist()
        selected_cid = st.selectbox("Select Customer", customer_ids)
        n_recs = st.slider("Number of recommendations", 3, 10, 5)

    customer_recs = rec_engine.recommend(selected_cid, n=n_recs)
    cat_recs      = rec_engine.top_category_recs(selected_cid, n=3)

    with col_out:
        if customer_recs:
            row = df[df['Customer ID'] == selected_cid]
            if len(row) > 0:
                r = row.iloc[0]
                st.markdown(f"""
                <div style="background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:14px 18px;margin-bottom:14px;">
                <div style="font-family:Space Grotesk;font-weight:600;color:#e6edf3;margin-bottom:8px;">Customer {selected_cid}</div>
                <div style="display:flex;gap:16px;font-size:12px;color:#8b949e;">
                  <span>Tier: <b style="color:#e6edf3;">{r.get('loyalty_tier','?')}</b></span>
                  <span>Segment: <b style="color:#e6edf3;">{r.get('persona','?')}</b></span>
                  <span>Churn Risk: <b style="color:#f59e0b;">{r.get('pred_churn_prob',0):.1%}</b></span>
                  <span>CLV: <b style="color:#10b981;">£{r.get('predicted_clv_12m',0):,.0f}</b></span>
                </div></div>
                """, unsafe_allow_html=True)

        rec_cols = st.columns(min(n_recs, 5))
        for i, rec in enumerate(customer_recs[:5]):
            with rec_cols[i]:
                st.markdown(f"""
                <div style="background:var(--surface2);border:1px solid var(--border);border-radius:10px;
                     padding:14px;text-align:center;height:130px;display:flex;flex-direction:column;
                     justify-content:center;align-items:center;">
                  <div style="font-size:11px;color:var(--muted);margin-bottom:6px;">#{rec['rank']}</div>
                  <div style="font-size:12px;font-weight:600;color:#e6edf3;margin-bottom:6px;line-height:1.3;">{rec['name'][:30]}</div>
                  <div style="font-size:10px;color:#7c3aed;">{rec['category']}</div>
                  <div style="font-size:10px;color:var(--muted);margin-top:4px;">score: {rec['score']:.3f}</div>
                </div>""", unsafe_allow_html=True)

    if cat_recs:
        st.markdown('<div class="section-header">Recommended Categories to Explore</div>', unsafe_allow_html=True)
        cat_cols = st.columns(len(cat_recs))
        for i, cr in enumerate(cat_recs):
            with cat_cols[i]:
                st.markdown(f"""
                <div class="insight-card info">
                <div class="insight-title">📦 {cr['category']}</div>
                <div class="insight-body">Example: {cr['example'][:40]}</div>
                </div>""", unsafe_allow_html=True)

    # Batch recs for high-risk customers
    st.markdown('<div class="section-header">Batch Recommendations · Top At-Risk Customers</div>', unsafe_allow_html=True)
    top_risk_ids = df[df['pred_churn_prob'] >= churn_thresh].nlargest(10, 'predicted_clv_12m')['Customer ID'].tolist()
    if top_risk_ids:
        batch_df = batch_recommend(rec_engine, top_risk_ids, n=3)
        if not batch_df.empty:
            st.dataframe(batch_df[['Customer ID','rank','name','category','reason']],
                         use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 · AI COPILOT
# ══════════════════════════════════════════════════════════════════════════════

with tab_copilot:
    st.markdown('<div class="section-header">AI Retention Copilot · Powered by Claude (Phase 7)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">LLM-powered customer analyst. Select a customer to generate a structured business analyst report with churn explanation, CLV analysis, and personalised intervention plan.</div>', unsafe_allow_html=True)

    col_sel, col_report = st.columns([1, 2])
    with col_sel:
        # Show high-risk customers for easy selection
        high_risk = df[df['pred_churn_prob'] >= churn_thresh].nlargest(30, 'predicted_clv_12m')
        cid_options = high_risk['Customer ID'].tolist()
        selected_for_report = st.selectbox("Select High-Risk Customer", cid_options,
                                            key='copilot_customer')

        if st.button("🤖 Generate AI Analyst Report", key='gen_report'):
            row = df[df['Customer ID'] == selected_for_report]
            if len(row) > 0:
                customer_data = row.iloc[0].to_dict()
                recs = rec_engine.recommend(selected_for_report, n=5)
                seg_row = seg_analytics[seg_analytics['persona'] == customer_data.get('persona','')]
                seg_desc = ""
                if len(seg_row) > 0:
                    from retainiq.segmentation.personas import PERSONA_RULES
                    for name, desc, _, _ in PERSONA_RULES:
                        if name == customer_data.get('persona',''):
                            seg_desc = desc; break

                with st.spinner("🧠 Generating analyst report…"):
                    try:
                        report = asyncio.run(
                            generate_customer_report_async(customer_data, recs, seg_desc)
                        )
                    except Exception:
                        report = _fallback_report(customer_data)

                st.session_state['copilot_report'] = report
                st.session_state['copilot_customer_data'] = customer_data

    with col_report:
        if 'copilot_report' in st.session_state:
            report = st.session_state['copilot_report']
            cd     = st.session_state['copilot_customer_data']

            # Executive summary
            st.markdown(f"""
            <div class="report-card">
            <div class="report-section-title">📋 Executive Summary</div>
            <p style="font-size:13px;color:#e6edf3;line-height:1.7;">{report.get('executive_summary','N/A')}</p>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                ca = report.get('churn_analysis',{})
                drivers = "<br>".join([f"• {d}" for d in ca.get('primary_drivers',[])])
                st.markdown(f"""
                <div class="report-card">
                <div class="report-section-title">⚠️ Churn Analysis · {ca.get('risk_level','N/A')}</div>
                <p style="font-size:12px;color:#e6edf3;line-height:1.6;">{ca.get('explanation','')}</p>
                <div style="font-size:11px;color:#8b949e;margin-top:8px;">{drivers}</div>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                clva = report.get('clv_analysis',{})
                st.markdown(f"""
                <div class="report-card">
                <div class="report-section-title">💰 CLV Analysis · {clva.get('value_tier','N/A')}</div>
                <div style="display:flex;gap:16px;margin-bottom:8px;">
                  <div><div style="font-size:10px;color:#8b949e;">Historical</div>
                  <div style="font-family:Space Grotesk;font-size:18px;font-weight:700;color:#10b981;">{clva.get('historical_value','N/A')}</div></div>
                  <div><div style="font-size:10px;color:#8b949e;">Predicted 12m</div>
                  <div style="font-family:Space Grotesk;font-size:18px;font-weight:700;color:#7c3aed;">{clva.get('predicted_12m','N/A')}</div></div>
                </div>
                <p style="font-size:12px;color:#e6edf3;">{clva.get('explanation','')}</p>
                </div>
                """, unsafe_allow_html=True)

            iv = report.get('intervention',{})
            st.markdown(f"""
            <div class="report-card">
            <div class="report-section-title">🎯 Recommended Intervention</div>
            <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:10px;">
              <span style="background:rgba(124,58,237,0.2);border:1px solid #7c3aed;border-radius:6px;padding:3px 10px;font-size:11px;color:#a78bfa;">{iv.get('channel','Email')}</span>
              <span style="background:rgba(245,158,11,0.2);border:1px solid #f59e0b;border-radius:6px;padding:3px 10px;font-size:11px;color:#fcd34d;">{iv.get('timing','This Week')}</span>
              <span style="background:rgba(16,185,129,0.2);border:1px solid #10b981;border-radius:6px;padding:3px 10px;font-size:11px;color:#6ee7b7;">{iv.get('action_urgency',iv.get('timing',''))}</span>
            </div>
            <p style="font-size:13px;font-weight:600;color:#e6edf3;margin-bottom:6px;">{iv.get('recommended_action','')}</p>
            <p style="font-size:12px;color:#8b949e;">{iv.get('rationale','')}</p>
            <p style="font-size:12px;color:#06b6d4;margin-top:6px;"><b>Offer:</b> {iv.get('offer','')}</p>
            </div>
            """, unsafe_allow_html=True)

            bi = report.get('business_impact',{})
            st.markdown(f"""
            <div class="report-card">
            <div class="report-section-title">📊 Business Impact</div>
            <div style="display:flex;gap:24px;">
              <div><div style="font-size:10px;color:#8b949e;">Revenue at Risk</div>
              <div style="font-family:Space Grotesk;font-size:18px;font-weight:700;color:#ef4444;">{bi.get('revenue_at_risk','N/A')}</div></div>
              <div><div style="font-size:10px;color:#8b949e;">If Retained</div>
              <div style="font-family:Space Grotesk;font-size:18px;font-weight:700;color:#10b981;">{bi.get('retention_value','N/A')}</div></div>
              <div><div style="font-size:10px;color:#8b949e;">Priority Score</div>
              <div style="font-family:Space Grotesk;font-size:24px;font-weight:700;color:#7c3aed;">{bi.get('priority_score','?')}/10</div></div>
            </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("👆 Select a customer and click 'Generate AI Analyst Report' to get started.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 · MLOPS
# ══════════════════════════════════════════════════════════════════════════════

with tab_mlops:
    st.markdown('<div class="section-header">MLOps · Experiment Tracking & Model Registry (Phase 8)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Lightweight experiment tracker (MLflow-compatible API). Tracks params, metrics, model versions, and deployment status.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Model Registry**")
        all_models = registry.all_models()
        for model_name, n_versions in all_models.items():
            prod = registry.get_production_model(model_name)
            if prod:
                metrics_str = " · ".join([f"{k}: {v:.3f}" for k, v in list(prod['metrics'].items())[:3]])
                status_color = '#10b981' if prod['status'] == 'Production' else '#f59e0b'
                st.markdown(f"""
                <div style="background:var(--surface2);border:1px solid var(--border);border-radius:10px;
                     padding:14px 18px;margin-bottom:10px;border-left:3px solid {status_color};">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                    <span style="font-family:Space Grotesk;font-weight:600;color:#e6edf3;">{model_name}</span>
                    <span style="background:rgba(16,185,129,0.2);border:1px solid #10b981;border-radius:4px;
                         padding:2px 8px;font-size:10px;color:#6ee7b7;">{prod['status']}</span>
                  </div>
                  <div style="font-size:11px;color:#8b949e;">{metrics_str}</div>
                  <div style="font-size:10px;color:#30363d;margin-top:4px;">v{prod['version']} · {n_versions} version(s) · run: {prod['run_id'][:20]}…</div>
                </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("**Recent Experiment Runs**")
        runs = tracker.list_runs()[:8]
        if runs:
            run_rows = []
            for run in runs:
                run_rows.append({
                    'Run Name': run.run_name,
                    'Status':   run.status,
                    'AUC':      f"{run.latest_metric('auc'):.3f}" if run.latest_metric('auc') else 'N/A',
                    'Start':    run.start_time[:19],
                })
            st.dataframe(pd.DataFrame(run_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No runs logged yet.")

    st.markdown('<div class="section-header">Model Performance History</div>', unsafe_allow_html=True)
    all_runs = tracker.compare_runs()
    if all_runs:
        runs_df = pd.DataFrame(all_runs)
        if 'auc' in runs_df.columns:
            runs_df_plot = runs_df[runs_df['auc'].notna()].head(20)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=runs_df_plot['start'], y=runs_df_plot['auc'],
                mode='markers+lines', name='Test AUC',
                line=dict(color='#7c3aed'), marker=dict(size=8)))
            fig.update_layout(title='AUC Across Experiment Runs',
                xaxis_title='Run Time', yaxis_title='AUC', **PT)
            st.plotly_chart(fig, use_container_width=True)

    # Architecture explanation
    st.markdown('<div class="section-header">Production Architecture</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:24px 32px;">
      <div style="display:flex;align-items:center;gap:0;flex-wrap:wrap;justify-content:center;">
        <div style="text-align:center;padding:10px 16px;background:rgba(124,58,237,0.15);border:1px solid #7c3aed;border-radius:10px;min-width:100px;">
          <div style="font-size:18px;">📦</div><div style="font-size:11px;font-weight:600;color:#e6edf3;margin-top:3px;">Transaction Data</div>
        </div>
        <div style="padding:0 6px;color:#30363d;font-size:18px;">→</div>
        <div style="text-align:center;padding:10px 16px;background:rgba(6,182,212,0.1);border:1px solid #06b6d4;border-radius:10px;min-width:100px;">
          <div style="font-size:18px;">⚙️</div><div style="font-size:11px;font-weight:600;color:#e6edf3;margin-top:3px;">Feature Eng (25+)</div>
        </div>
        <div style="padding:0 6px;color:#30363d;font-size:18px;">→</div>
        <div style="text-align:center;padding:10px 16px;background:rgba(124,58,237,0.1);border:1px solid #7c3aed;border-radius:10px;min-width:100px;">
          <div style="font-size:18px;">🔮</div><div style="font-size:11px;font-weight:600;color:#e6edf3;margin-top:3px;">GBM Churn + CLV</div>
        </div>
        <div style="padding:0 6px;color:#30363d;font-size:18px;">→</div>
        <div style="text-align:center;padding:10px 16px;background:rgba(16,185,129,0.1);border:1px solid #10b981;border-radius:10px;min-width:100px;">
          <div style="font-size:18px;">🎯</div><div style="font-size:11px;font-weight:600;color:#e6edf3;margin-top:3px;">Uplift + Recs</div>
        </div>
        <div style="padding:0 6px;color:#30363d;font-size:18px;">→</div>
        <div style="text-align:center;padding:10px 16px;background:rgba(245,158,11,0.1);border:1px solid #f59e0b;border-radius:10px;min-width:100px;">
          <div style="font-size:18px;">🤖</div><div style="font-size:11px;font-weight:600;color:#e6edf3;margin-top:3px;">AI Copilot</div>
        </div>
        <div style="padding:0 6px;color:#30363d;font-size:18px;">→</div>
        <div style="text-align:center;padding:10px 16px;background:rgba(6,182,212,0.1);border:1px solid #06b6d4;border-radius:10px;min-width:100px;">
          <div style="font-size:18px;">⚗️</div><div style="font-size:11px;font-weight:600;color:#e6edf3;margin-top:3px;">MLOps Registry</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 9 · EXECUTIVE ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

with tab_exec:
    st.markdown('<div class="section-header">Executive Analytics Dashboard (Phase 9)</div>', unsafe_allow_html=True)

    rar = compute_revenue_at_risk(df)
    c1, c2, c3 = st.columns(3)
    with c1: st.markdown(kpi("Total CLV Portfolio",   f"£{rar['total_clv']/1e6:.1f}M", "12m forward-looking"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("Revenue at Risk",       f"£{rar['total_at_risk']/1e3:.0f}K", f"{rar['risk_rate']:.1%} of portfolio", '#ef4444'), unsafe_allow_html=True)
    with c3:
        ce = compute_customer_equity(df)
        st.markdown(kpi("Top 10% CLV Share", f"{ce['pareto_80_pct']:.0%}", "of customers → 80% of value", '#f59e0b'), unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        # Cohort retention heatmap
        try:
            cohort = compute_cohort_retention(tx_df, n_cohorts=10)
            fig = px.imshow(cohort, color_continuous_scale='Viridis',
                title='Cohort Retention Heatmap (% retained by month)',
                labels=dict(x='Months Since Acquisition', y='Cohort', color='Retention'),
                text_auto='.0%', aspect='auto')
            apply_theme(fig); st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Cohort chart unavailable: {e}")

    with col2:
        # Revenue forecast
        try:
            fcast = forecast_revenue(tx_df, n_months=6)
            fig = go.Figure()
            hist = fcast[fcast['type'] == 'Actual']
            fore = fcast[fcast['type'] == 'Forecast']
            fig.add_trace(go.Scatter(x=hist['month'], y=hist['revenue'],
                mode='lines', name='Actual', line=dict(color='#7c3aed', width=2)))
            fig.add_trace(go.Scatter(
                x=pd.concat([fore['month'], fore['month'][::-1]]),
                y=pd.concat([fore['upper'], fore['lower'][::-1]]),
                fill='toself', fillcolor='rgba(6,182,212,0.1)',
                line=dict(color='rgba(0,0,0,0)'), name='Uncertainty', showlegend=True))
            fig.add_trace(go.Scatter(x=fore['month'], y=fore['revenue'],
                mode='lines', name='Forecast', line=dict(color='#06b6d4', width=2, dash='dash')))
            fig.update_layout(title='Revenue Forecast (6 months)', **PT)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Forecast unavailable: {e}")

    col3, col4 = st.columns(2)
    with col3:
        # Revenue at risk by tier
        fig = px.bar(rar['by_tier'], x='loyalty_tier', y='clv_at_risk',
            color='avg_churn_prob', title='Revenue at Risk by Tier',
            color_continuous_scale=['#10b981','#f59e0b','#ef4444'],
            text=rar['by_tier']['clv_at_risk'].map('£{:,.0f}'.format))
        fig.update_traces(textposition='outside'); apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        # Segment profitability
        sp = compute_segment_profitability(df)
        fig = px.bar(sp.head(8), x='persona', y='profit_per_customer',
            color='churn_rate', title='Profit per Customer by Segment (45% margin)',
            color_continuous_scale=['#10b981','#f59e0b','#ef4444'],
            text=sp['profit_per_customer'].head(8).map('£{:,.0f}'.format))
        fig.update_traces(textposition='outside'); apply_theme(fig)
        fig.update_xaxes(tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    # Retention curve
    st.markdown('<div class="section-header">Average Monthly Retention Curve</div>', unsafe_allow_html=True)
    try:
        ret_curve = compute_retention_curve(tx_df)
        fig = px.line(ret_curve, x='months_since_acquisition', y='avg_retention_rate',
            title='Average Customer Retention Over Time',
            labels={'months_since_acquisition':'Months Since First Purchase',
                    'avg_retention_rate':'Avg Retention Rate'})
        fig.update_traces(line=dict(color='#7c3aed', width=2.5))
        fig.add_hline(y=0.5, line_dash='dot', line_color='#f59e0b', annotation_text='50% threshold')
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Retention curve unavailable: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 10 · LOYALTY ENGINE
# ══════════════════════════════════════════════════════════════════════════════

with tab_loyalty:
    st.markdown('<div class="section-header">Loyalty Tier Engine · CLV-Percentile Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Tiers assigned by predicted 12-month CLV percentiles: Platinum (top 10%) · Gold (10–30%) · Silver (30–60%) · Bronze (bottom 40%)</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        tier_m = df.groupby('loyalty_tier', observed=True).agg(
            count=('Customer ID','count'), avg_clv=('predicted_clv_12m','mean'),
            avg_order=('aov','mean'), avg_freq=('frequency','mean'),
            churn_rate=('churn','mean'), avg_rev=('monetary','mean'),
        ).reset_index().round(2)
        fig = px.bar(tier_m, x='loyalty_tier', y='avg_clv',
            color='loyalty_tier', color_discrete_map=TIER_COLORS,
            title='Average Predicted CLV by Tier', text='avg_clv')
        fig.update_traces(texttemplate='£%{text:,.0f}', textposition='outside')
        apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure(go.Pie(
            labels=tier_m['loyalty_tier'].astype(str).tolist(),
            values=tier_m['avg_rev'].tolist(),
            marker_colors=[TIER_COLORS.get(str(t),'#8b949e') for t in tier_m['loyalty_tier']],
            hole=0.5))
        fig.update_layout(title='Historical Revenue Share by Tier',
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(22,27,34,0.9)',
            font=dict(family='Inter',color='#8b949e',size=12),
            title_font=dict(family='Space Grotesk',color='#e6edf3',size=15),
            legend=dict(bgcolor='rgba(22,27,34,0.8)',bordercolor='#30363d',borderwidth=1),
            margin=dict(l=40,r=20,t=50,b=40))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">Tier Statistics</div>', unsafe_allow_html=True)
    display = tier_m.copy()
    display.columns = ['Tier','Customers','Avg Pred CLV (£)','Avg AOV (£)','Avg Freq','Churn Rate','Avg Revenue (£)']
    display['Churn Rate']       = display['Churn Rate'].map('{:.1%}'.format)
    display['Avg Pred CLV (£)'] = display['Avg Pred CLV (£)'].map('£{:,.0f}'.format)
    display['Avg AOV (£)']      = display['Avg AOV (£)'].map('£{:,.2f}'.format)
    display['Avg Revenue (£)']  = display['Avg Revenue (£)'].map('£{:,.0f}'.format)
    st.dataframe(display, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 11 · INTERVENTIONS
# ══════════════════════════════════════════════════════════════════════════════

with tab_interventions:
    st.markdown('<div class="section-header">Personalised Retention Interventions with ROI Simulation</div>', unsafe_allow_html=True)

    col_sim, col_out = st.columns([1, 2])
    with col_sim:
        st.markdown("#### Configure Campaign")
        intervention_type = st.selectbox("Intervention Type", [
            "Win-back Discount", "Re-engagement Nudge", "Tier Upgrade Offer",
            "Referral Program", "Birthday/Anniversary Reward", "Cross-sell Personalisation"
        ])
        discount_pct = st.slider("Discount %", 5, 40, 15)
        target_tier  = st.multiselect("Target Tier(s)",
            ['Platinum','Gold','Silver','Bronze'], default=['Silver','Bronze'])
        target_quad  = st.multiselect("Target Quadrant(s)",
            ['🎯 Priority Target','🏆 Loyalty Investment','⚠️ Low Responder','✅ Maintain'],
            default=['🎯 Priority Target'])
        risk_min     = st.slider("Min churn score", 0.0, 1.0, 0.4, 0.05)
        budget_k     = st.slider("Budget (£ thousands)", 1, 200, 30, 5)
        cac          = st.slider("Cost per customer (£)", 1, 50, 8)

    UPLIFT_MAP = {
        "Win-back Discount": 0.22, "Re-engagement Nudge": 0.12,
        "Tier Upgrade Offer": 0.18, "Referral Program": 0.10,
        "Birthday/Anniversary Reward": 0.09, "Cross-sell Personalisation": 0.08,
    }
    base_uplift = UPLIFT_MAP[intervention_type]
    uplift = min(base_uplift + (discount_pct - 10) * 0.004, 0.35)

    targeted = df[
        (df['loyalty_tier'].isin(target_tier)) &
        (df['pred_churn_prob'] >= risk_min) &
        (df['targeting_quadrant'].isin(target_quad))
    ].copy()

    n_t      = len(targeted)
    avg_clv  = targeted['predicted_clv_12m'].mean() if n_t > 0 else 0
    avg_aov  = targeted['aov'].mean() if n_t > 0 else 0

    roi_calc = compute_retention_roi(n_t, uplift, avg_clv, cac, discount_pct/100, avg_aov)

    with col_out:
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.markdown(kpi("Targeted", f"{n_t:,}", f"{len(target_tier)} tier(s)"), unsafe_allow_html=True)
        with c2: st.markdown(kpi("Uplift",   f"{uplift:.0%}", intervention_type[:16]), unsafe_allow_html=True)
        with c3: st.markdown(kpi("Customers Saved", f"{roi_calc['customers_saved']:,}", "estimated", '#10b981'), unsafe_allow_html=True)
        with c4:
            roi_c = '#10b981' if roi_calc['roi_pct'] > 0 else '#ef4444'
            st.markdown(kpi("Est. ROI", f"{roi_calc['roi_pct']:+.0f}%", f"payback: {roi_calc['payback_months']:.1f}m", roi_c), unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        if n_t > 0:
            fig = px.histogram(targeted, x='pred_churn_prob', color='loyalty_tier',
                title=f'Risk Profile · {n_t:,} Targeted Customers',
                nbins=30, barmode='stack', opacity=0.85, color_discrete_map=TIER_COLORS)
            apply_theme(fig); st.plotly_chart(fig, use_container_width=True)

    with col_b:
        roi_breakdown = {
            'Revenue Saved':   roi_calc['revenue_saved'],
            'Campaign Cost':  -roi_calc['campaign_cost'],
            'Discount Cost':  -roi_calc['discount_cost'],
            'Net Benefit':     roi_calc['net_benefit'],
        }
        colors = ['#10b981','#ef4444','#f59e0b','#7c3aed']
        fig = go.Figure(go.Bar(
            x=list(roi_breakdown.keys()),
            y=list(roi_breakdown.values()),
            marker_color=colors,
            text=[f'£{abs(v):,.0f}' for v in roi_breakdown.values()],
            textposition='outside'
        ))
        fig.update_layout(title='ROI Breakdown', **PT)
        st.plotly_chart(fig, use_container_width=True)

    # Action list
    if n_t > 0:
        st.markdown('<div class="section-header">Top Priority Customers for this Campaign</div>', unsafe_allow_html=True)
        action_map = {
            "Win-back Discount":            f"💸 {discount_pct}% one-time win-back voucher",
            "Re-engagement Nudge":          "📱 Personalised push/email with product rec",
            "Tier Upgrade Offer":           "🏆 Conditional tier upgrade if spend met",
            "Referral Program":             "🤝 Refer friends for £10 credit each",
            "Birthday/Anniversary Reward":  "🎂 Personalised anniversary reward",
            "Cross-sell Personalisation":   "🛍 Top 3 product recs from purchase history",
        }
        show = targeted.nlargest(min(20, n_t), 'pred_churn_prob')[[
            'Customer ID','loyalty_tier','targeting_quadrant','pred_churn_prob',
            'uplift_score','predicted_clv_12m','recency','persona'
        ]].copy()
        show['action']            = action_map[intervention_type]
        show['pred_churn_prob']   = show['pred_churn_prob'].map('{:.1%}'.format)
        show['uplift_score']      = show['uplift_score'].map('{:.3f}'.format)
        show['predicted_clv_12m'] = show['predicted_clv_12m'].map('£{:,.0f}'.format)
        show.columns = ['Customer ID','Tier','Quadrant','Churn Risk','Uplift',
                        'Pred CLV (12m)','Recency (d)','Segment','Recommended Action']
        st.dataframe(show, use_container_width=True, hide_index=True)
