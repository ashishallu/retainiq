"""
RetainIQ · MLOps & Experiment Tracking (Phase 8)

Implements a lightweight MLflow-equivalent:
  - Experiment tracking (params, metrics, artifacts)
  - Model registry with versioning
  - Reproducibility via experiment logs
  - JSON-based persistent storage (no DB required)

In production: swap backend with mlflow.tracking.MlflowClient()
"""

import os
import json
import hashlib
import datetime
from pathlib import Path
from typing import Any, Optional
import warnings
warnings.filterwarnings('ignore')


_DEFAULT_EXP_DIR = Path(__file__).parent.parent / 'experiments'
EXPERIMENTS_DIR = Path(os.environ.get('RETAINIQ_EXPERIMENTS_DIR', str(_DEFAULT_EXP_DIR)))


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT RUN
# ──────────────────────────────────────────────────────────────────────────────

class Run:
    """A single experiment run with params, metrics, tags, and artifacts."""

    def __init__(self, run_id: str, experiment: str, run_name: str = ""):
        self.run_id     = run_id
        self.experiment = experiment
        self.run_name   = run_name
        self.params     = {}
        self.metrics    = {}
        self.tags       = {}
        self.artifacts  = []
        self.status     = "RUNNING"
        self.start_time = datetime.datetime.utcnow().isoformat()
        self.end_time   = None
        self._path      = EXPERIMENTS_DIR / experiment / f"{run_id}.json"

    def log_param(self, key: str, value: Any):
        self.params[key] = value
        self._save()

    def log_params(self, params: dict):
        self.params.update(params)
        self._save()

    def log_metric(self, key: str, value: float, step: int = 0):
        if key not in self.metrics:
            self.metrics[key] = []
        self.metrics[key].append({'value': float(value), 'step': step})
        self._save()

    def log_metrics(self, metrics: dict, step: int = 0):
        for k, v in metrics.items():
            self.log_metric(k, v, step)

    def set_tag(self, key: str, value: str):
        self.tags[key] = str(value)
        self._save()

    def log_artifact(self, name: str, content: Any):
        self.artifacts.append({'name': name, 'content': str(content)[:500]})
        self._save()

    def end(self, status: str = "FINISHED"):
        self.status   = status
        self.end_time = datetime.datetime.utcnow().isoformat()
        self._save()

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, 'w') as f:
            json.dump(self._to_dict(), f, indent=2)

    def _to_dict(self) -> dict:
        return {
            'run_id':     self.run_id,
            'experiment': self.experiment,
            'run_name':   self.run_name,
            'params':     self.params,
            'metrics':    self.metrics,
            'tags':       self.tags,
            'artifacts':  self.artifacts,
            'status':     self.status,
            'start_time': self.start_time,
            'end_time':   self.end_time,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'Run':
        r = cls(d['run_id'], d['experiment'], d.get('run_name', ''))
        r.params    = d.get('params', {})
        r.metrics   = d.get('metrics', {})
        r.tags      = d.get('tags', {})
        r.artifacts = d.get('artifacts', [])
        r.status    = d.get('status', 'FINISHED')
        r.start_time= d.get('start_time', '')
        r.end_time  = d.get('end_time', '')
        return r

    def latest_metric(self, key: str) -> Optional[float]:
        vals = self.metrics.get(key, [])
        return vals[-1]['value'] if vals else None


# ──────────────────────────────────────────────────────────────────────────────
# TRACKER
# ──────────────────────────────────────────────────────────────────────────────

class ExperimentTracker:
    """
    Lightweight experiment tracker.
    API mirrors mlflow for easy migration.
    """

    def __init__(self, experiment: str = "retainiq_churn"):
        self.experiment = experiment
        self._dir = EXPERIMENTS_DIR / experiment
        self._dir.mkdir(parents=True, exist_ok=True)
        self._active_run: Optional[Run] = None

    def start_run(self, run_name: str = "") -> Run:
        ts = datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        run_id = f"{ts}_{hashlib.md5(run_name.encode()).hexdigest()[:6]}"
        self._active_run = Run(run_id, self.experiment, run_name)
        return self._active_run

    def end_run(self):
        if self._active_run:
            self._active_run.end()
            self._active_run = None

    def log_model_run(self, model_name: str, params: dict, metrics: dict,
                       tags: dict = None) -> Run:
        """Convenience: log a complete model training run."""
        run = self.start_run(run_name=model_name)
        run.log_params(params)
        run.log_metrics(metrics)
        if tags:
            for k, v in tags.items():
                run.set_tag(k, v)
        run.set_tag('model_name', model_name)
        run.end()
        return run

    def list_runs(self) -> list:
        """Return all runs for this experiment, sorted by start time desc."""
        runs = []
        for f in self._dir.glob('*.json'):
            try:
                with open(f) as fp:
                    d = json.load(fp)
                runs.append(Run.from_dict(d))
            except Exception:
                pass
        return sorted(runs, key=lambda r: r.start_time, reverse=True)

    def get_best_run(self, metric: str = 'auc', higher_is_better: bool = True) -> Optional[Run]:
        """Return the run with the best value for a given metric."""
        runs = [r for r in self.list_runs() if r.latest_metric(metric) is not None]
        if not runs:
            return None
        return sorted(runs, key=lambda r: r.latest_metric(metric),
                       reverse=higher_is_better)[0]

    def compare_runs(self) -> list:
        """Return list of run dicts for comparison table."""
        rows = []
        for run in self.list_runs():
            row = {
                'run_id':   run.run_id,
                'run_name': run.run_name,
                'status':   run.status,
                'start':    run.start_time,
            }
            # Flatten latest metrics
            for k, vals in run.metrics.items():
                row[k] = vals[-1]['value'] if vals else None
            # Key params
            for k, v in run.params.items():
                row[f'param_{k}'] = v
            rows.append(row)
        return rows


# ──────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRY
# ──────────────────────────────────────────────────────────────────────────────

class ModelRegistry:
    """
    Simple model version registry.
    Tracks: model name, version, metrics, status (Staging/Production/Archived)
    """

    def __init__(self):
        self._path = EXPERIMENTS_DIR / 'model_registry.json'
        self._registry = self._load()

    def _load(self) -> dict:
        if self._path.exists():
            try:
                with open(self._path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save(self):
        EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(self._path, 'w') as f:
            json.dump(self._registry, f, indent=2)

    def register(self, model_name: str, run_id: str, metrics: dict,
                  params: dict, status: str = "Staging") -> str:
        if model_name not in self._registry:
            self._registry[model_name] = []

        version = len(self._registry[model_name]) + 1
        entry = {
            'version':    version,
            'run_id':     run_id,
            'metrics':    metrics,
            'params':     params,
            'status':     status,
            'registered': datetime.datetime.utcnow().isoformat(),
        }
        self._registry[model_name].append(entry)
        self._save()
        return f"v{version}"

    def promote(self, model_name: str, version: int, status: str = "Production"):
        if model_name in self._registry:
            for entry in self._registry[model_name]:
                if entry['version'] == version:
                    entry['status'] = status
                elif status == "Production" and entry['status'] == "Production":
                    entry['status'] = "Archived"  # demote old production
            self._save()

    def get_production_model(self, model_name: str) -> Optional[dict]:
        entries = self._registry.get(model_name, [])
        prod = [e for e in entries if e['status'] == "Production"]
        return prod[-1] if prod else (entries[-1] if entries else None)

    def list_versions(self, model_name: str) -> list:
        return self._registry.get(model_name, [])

    def all_models(self) -> dict:
        return {k: len(v) for k, v in self._registry.items()}


# ──────────────────────────────────────────────────────────────────────────────
# CONVENIENCE: Auto-log a churn model training run
# ──────────────────────────────────────────────────────────────────────────────

def log_churn_model(model_results: dict, churn_days: int, n_customers: int,
                     tracker: ExperimentTracker = None,
                     registry: ModelRegistry = None) -> tuple:
    """Log a complete churn model training run and register it."""
    if tracker is None:
        tracker = ExperimentTracker('churn_prediction')
    if registry is None:
        registry = ModelRegistry()

    r = model_results['report']
    metrics = {
        'auc':          model_results['auc'],
        'cv_auc_mean':  float(model_results['cv_scores'].mean()),
        'cv_auc_std':   float(model_results['cv_scores'].std()),
        'precision_1':  r['1']['precision'],
        'recall_1':     r['1']['recall'],
        'f1_1':         r['1']['f1-score'],
        'avg_precision':model_results.get('avg_precision', 0),
    }
    params = {
        'churn_days':   churn_days,
        'n_customers':  n_customers,
        'n_estimators': 200,
        'max_depth':    4,
        'learning_rate':0.05,
        'smote':        True,
    }
    run = tracker.log_model_run(
        'GBM_Churn_Classifier', params, metrics,
        tags={'framework': 'sklearn', 'dataset': 'Online Retail II'}
    )
    version = registry.register('ChurnClassifier', run.run_id, metrics, params, status='Production')
    return run, version


def log_clv_model(predictor, tracker: ExperimentTracker = None,
                   registry: ModelRegistry = None) -> tuple:
    """Log CLV model training."""
    if tracker is None:
        tracker = ExperimentTracker('clv_prediction')
    if registry is None:
        registry = ModelRegistry()

    metrics = {
        'r2':       predictor.r2 or 0,
        'mae':      predictor.mae or 0,
        'cv_r2_mean': float(predictor.cv_scores.mean()) if predictor.cv_scores is not None else 0,
    }
    params = {
        'n_estimators': 200,
        'max_depth':    4,
        'learning_rate':0.05,
        'target':       'log1p(future_12m_revenue)',
    }
    run = tracker.log_model_run(
        'GBM_CLV_Regressor', params, metrics,
        tags={'framework': 'sklearn', 'oot_split': 'True'}
    )
    version = registry.register('CLVPredictor', run.run_id, metrics, params, status='Production')
    return run, version
