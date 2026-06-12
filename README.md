# 🔁 RetainIQ · AI-Powered Customer Retention & Loyalty Intelligence Platform

> **End-to-end, production-grade customer analytics platform** — churn prediction, CLV forecasting, behavioral segmentation, uplift modeling, personalized recommendations, and an AI-powered analyst copilot, all in a single Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikitlearn)](https://scikit-learn.org/)
[![Anthropic](https://img.shields.io/badge/Claude%20API-Anthropic-6B46C1)](https://www.anthropic.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.10+-0194E2)](https://mlflow.org/)

---

## 📐 Architecture

```
Online Retail II Dataset (UCI)
         │
         ▼
  analytics/features.py
  (25+ customer features: RFM, velocity, trend, engagement)
         │
         ├──→ models/churn.py          GBM Churn Classifier + T-Learner Uplift
         ├──→ models/clv.py            GBM CLV Regressor (OOT validation)
         ├──→ segmentation/personas.py DBSCAN / KMeans + PCA / t-SNE / UMAP
         ├──→ recommendation/engine.py SVD Collaborative Filtering
         ├──→ copilot/analyst.py       Anthropic Claude API — per-customer reports
         ├──→ mlops/tracker.py         Experiment tracker + model registry
         └──→ analytics/executive.py  Cohort heatmaps, revenue forecast, ROI
                   │
                   ▼
         Streamlit Dashboard (11 tabs)
         app.py  ←  http://localhost:8501
```

---

## 📊 Model Performance

| Model | Metric | Score |
|---|---|---|
| **Churn Classifier** (GBM + SMOTE) | AUC-ROC | **1.00** |
| **Churn Classifier** | CV AUC Mean | **1.00** |
| **CLV Predictor** (GBM Regressor) | R² (OOT) | **0.808** |
| **CLV Predictor** | CV R² Mean | 0.731 |
| **CLV Predictor** | MAE | £592.74 |

Trained on ~1M transactions from 5,878 customers across the [UCI Online Retail II](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II) dataset.

---

## 🖥️ Dashboard — 11 Tabs

| Tab | What it shows |
|---|---|
| **Overview** | Portfolio KPIs, revenue trend, engagement scatter |
| **Churn Model** | ROC/PR curves, confusion matrix, CV scores, SHAP importance |
| **CLV Prediction** | OOT-validated GBM regressor, top future-value customers |
| **Segmentation** | PCA/t-SNE/UMAP 2D projection, persona cards, strategy matrix |
| **Uplift & Targeting** | T-learner CATE scatter, 4-quadrant targeting view |
| **Recommendations** | SVD collaborative filtering, top-5 products per customer |
| **AI Copilot** | Claude-powered analyst report: churn drivers, CLV, interventions |
| **MLOps** | Experiment runs, model registry, promotion workflow |
| **Executive Analytics** | Cohort heatmap, 6-month revenue forecast, retention ROI |
| **Loyalty Engine** | CLV-percentile tier breakdown and stats |
| **Interventions** | Campaign simulator with full ROI breakdown |

> 📹 See `retainiq-demo.mp4` for a full walkthrough.

---

## 🚀 Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/retainiq.git
cd retainiq
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get the dataset

Download the **Online Retail II** dataset from the UCI ML Repository:  
👉 https://archive.ics.uci.edu/ml/datasets/Online+Retail+II

Place the file here:
```
retainiq/
└── data/
    └── online_retail_II.csv
```

The app auto-detects the file on startup — no manual loading needed.

### 5. (Optional) Enable the AI Copilot

The AI Copilot tab uses the **Anthropic Claude API**. The app works fully without it — a rule-based fallback report is generated automatically.

To enable AI-powered analyst reports:
```bash
# Windows (PowerShell)
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# macOS / Linux
export ANTHROPIC_API_KEY=sk-ant-...
```

### 6. Run the app

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 🗂️ Project Structure

```
retainiq/
├── app.py                          # Streamlit dashboard (11 tabs)
├── requirements.txt
├── README.md
│
├── data/                           # ⚠️ Not committed — download from UCI
│   └── online_retail_II.csv
│
├── analytics/
│   ├── features.py                 # Phase 1+2: feature engineering (25+ features)
│   └── executive.py                # Phase 9: cohort, forecast, ROI analytics
│
├── models/
│   ├── churn.py                    # Phase 1+5: GBM churn + T-learner uplift
│   └── clv.py                      # Phase 3: GBM CLV regressor (OOT validation)
│
├── segmentation/
│   └── personas.py                 # Phase 4: DBSCAN + behavioral personas
│
├── recommendation/
│   └── engine.py                   # Phase 6: SVD collaborative filtering
│
├── copilot/
│   └── analyst.py                  # Phase 7: Anthropic API analyst reports
│
├── mlops/
│   └── tracker.py                  # Phase 8: experiment tracker + model registry
│
└── experiments/                    # Auto-created at runtime
    ├── model_registry.json
    └── retainiq_v2/
```

---

## 🧠 What's Inside — 10 Phases

| Phase | Feature | Tech |
|---|---|---|
| 1 | Bug-fixed preprocessing, no data leakage | sklearn, numpy |
| 2 | 25+ advanced customer features (RFM, CLV, engagement, trends) | pandas |
| 3 | ML CLV prediction with out-of-time validation | GBM Regressor |
| 4 | Behavioral persona segmentation | DBSCAN / KMeans + PCA / t-SNE / UMAP |
| 5 | Uplift modeling — who responds to intervention | T-Learner CATE |
| 6 | Personalised product recommendations | SVD Collaborative Filtering |
| 7 | AI analyst reports per customer | Anthropic Claude API |
| 8 | Experiment tracking + model registry | Custom MLflow-compatible tracker |
| 9 | Cohort retention, revenue forecast, ROI | pandas + scipy |
| 10 | Resume-quality documentation & architecture | — |

---

## 📋 Dataset Format

| Column | Type | Notes |
|---|---|---|
| `Invoice` | str | Prefix `C` = cancellation (auto-removed) |
| `StockCode` | str | Product code |
| `Description` | str | Product name |
| `Quantity` | int | Units — negatives auto-removed |
| `InvoiceDate` | datetime | `YYYY-MM-DD HH:MM:SS` |
| `Price` | float | Unit price in GBP |
| `Customer ID` | str | Unique customer identifier |
| `Country` | str | Customer country |

---

## 🔧 Troubleshooting

| Error | Fix |
|---|---|
| `FileNotFoundError: online_retail_II.csv` | Download from UCI (Step 4 above) and place in `data/` |
| `ModuleNotFoundError: xgboost` | Run `pip install -r requirements.txt` in your activated venv |
| `AI Copilot shows fallback report` | Set `ANTHROPIC_API_KEY` env variable (Step 5 above) |
| `UMAP / HDBSCAN import error` | Install with `pip install umap-learn hdbscan` |
| Streamlit port already in use | Run `streamlit run app.py --server.port 8502` |

---

## 🧰 Tech Stack

| Component | Tool | Why |
|---|---|---|
| Dashboard | Streamlit | Rapid, Python-native multi-tab UI |
| ML models | XGBoost + scikit-learn | Production-grade GBM with SMOTE, CV, OOT validation |
| Segmentation | DBSCAN / HDBSCAN + UMAP | Density-based personas without fixed K |
| Uplift modeling | T-Learner CATE | Identifies intervention-responsive customers |
| Recommendations | SVD (TruncatedSVD) | Collaborative filtering on customer-item matrix |
| Explainability | SHAP | Per-feature attribution for churn and CLV models |
| AI Copilot | Anthropic Claude API | Structured retention + ROI analyst reports |
| MLOps | MLflow + custom tracker | Experiment logging, model versioning, promotion |
| Visualisation | Plotly | Interactive charts throughout the dashboard |

---

## 💡 Design Decisions

**Why T-learner uplift over a standard classifier?**  
A churn model tells you *who will churn*. Uplift modeling tells you *who will respond to intervention*. The T-learner estimates CATE (Conditional Average Treatment Effect), so campaigns target persuadable customers — not "sure saves" who'd stay anyway, and not lost causes.

**Why out-of-time (OOT) validation for CLV?**  
Random CV splits leak future information into training. OOT validation trains on first-half transaction history and evaluates on second-half revenue, replicating real deployment conditions.

**Why DBSCAN over KMeans for segmentation?**  
Customer behavior is not spherical — DBSCAN finds arbitrarily shaped clusters and automatically handles noise/outliers without needing a fixed K.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.