# -*- coding: utf-8 -*-
"""
Automated Model Retraining Pipeline (Issue #454 + Issue #1241)

Retrains both models on fresh data, evaluates quality gates,
versions the artifacts, and promotes them with zero downtime.

Models:
  - sentiment   : VADER lexicon + custom crypto slang dictionary
  - price_predictor : scikit-learn LinearRegression pipeline

Sentiment evaluation (Issue #1241)
-----------------------------------
If a LabelStore with eval-split labels is available, the retraining
pipeline computes per-class and macro-average precision, recall, and F1
against the held-out eval set.  A configurable minimum macro-F1 threshold
can block model promotion.
"""

import os
import json
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.ml.model_registry import (
    save_model,
    promote_model,
    get_current_version,
    get_registry_status,
)
from src.ml.price_predictor import PricePredictor
from src.utils.logger import setup_logger
from src.utils.metrics import JOBS_RUN_TOTAL, MODEL_RETRAINING_TOTAL, MODEL_RETRAINING_DURATION

logger = setup_logger(__name__)

# Path to the custom crypto-slang lexicon file (JSON: {"word": score, ...})
_SLANG_LEXICON_PATH = Path(
    os.getenv("CRYPTO_SLANG_LEXICON", "./data/crypto_slang_lexicon.json")
)

# Path to the seed labels file (loaded once when no persistent store is open)
_SEED_LABELS_PATH = Path(
    os.getenv("SENTIMENT_SEED_LABELS", "./data/sentiment_seed_labels.json")
)

# Quality gates: minimum acceptable metrics before promotion
_MIN_SENTIMENT_COVERAGE = float(os.getenv("MIN_SENTIMENT_COVERAGE", "0.0"))
_MIN_PRICE_R2 = float(os.getenv("MIN_PRICE_R2", "-1.0"))  # permissive default

# Minimum macro-averaged F1 on the held-out eval set before sentiment is promoted.
# Set to 0.0 to disable the F1 gate while still reporting the metric.
_MIN_SENTIMENT_F1 = float(os.getenv("MIN_SENTIMENT_F1", "0.0"))

# Thread-safety: only one retraining run at a time
_retrain_lock = threading.Lock()

# Last run metadata (in-memory, also written to disk)
_last_run: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Sentiment model retraining
# ---------------------------------------------------------------------------

def _load_crypto_slang() -> Dict[str, float]:
    """
    Load the custom crypto-slang lexicon from disk.
    Returns an empty dict if the file doesn't exist yet.
    """
    if not _SLANG_LEXICON_PATH.exists():
        logger.warning(
            f"Crypto slang lexicon not found at {_SLANG_LEXICON_PATH}. "
            "Using base VADER lexicon only."
        )
        return {}

    with open(_SLANG_LEXICON_PATH) as fh:
        lexicon = json.load(fh)

    logger.info(f"Loaded {len(lexicon)} custom crypto-slang entries")
    return lexicon


def _build_sentiment_model() -> Tuple[SentimentIntensityAnalyzer, Dict[str, Any]]:
    """
    Build a VADER analyzer enriched with the latest crypto-slang lexicon.

    Returns:
        (analyzer, metrics_dict)
    """
    analyzer = SentimentIntensityAnalyzer()
    slang = _load_crypto_slang()

    if slang:
        analyzer.lexicon.update(slang)
        logger.info(f"Enriched VADER lexicon with {len(slang)} crypto-slang terms")

    metrics = {
        "base_lexicon_size": len(SentimentIntensityAnalyzer().lexicon),
        "custom_terms_added": len(slang),
        "total_lexicon_size": len(analyzer.lexicon),
        "coverage_ratio": len(slang) / max(len(analyzer.lexicon), 1),
    }
    return analyzer, metrics


# ---------------------------------------------------------------------------
# Sentiment evaluation against ground-truth labels (Issue #1241)
# ---------------------------------------------------------------------------

def _score_to_label(compound: float) -> str:
    """
    Convert a VADER compound score to a three-class label.

    VADER's conventional thresholds:
      compound >= 0.05  → positive
      compound <= -0.05 → negative
      otherwise         → neutral
    """
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def _compute_classification_metrics(
    y_true: List[str],
    y_pred: List[str],
    classes: Tuple[str, ...] = ("positive", "negative", "neutral"),
) -> Dict[str, Any]:
    """
    Compute per-class and macro-average precision, recall, and F1.

    Uses a manual implementation so we don't need scikit-learn imported
    at module level (keeping the optional-dependency pattern consistent
    with the rest of the pipeline).
    """
    if not y_true:
        return {
            "precision": {},
            "recall": {},
            "f1": {},
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "support": {},
            "n_samples": 0,
            "accuracy": 0.0,
        }

    per_class: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        support = sum(1 for t in y_true if t == cls)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    n = len(y_true)
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n if n > 0 else 0.0

    # Macro averages (unweighted, skipping classes with 0 support)
    active = [cls for cls in classes if per_class[cls]["support"] > 0]
    macro_p = (
        sum(per_class[c]["precision"] for c in active) / len(active) if active else 0.0
    )
    macro_r = (
        sum(per_class[c]["recall"] for c in active) / len(active) if active else 0.0
    )
    macro_f1 = (
        sum(per_class[c]["f1"] for c in active) / len(active) if active else 0.0
    )

    return {
        "precision": {c: per_class[c]["precision"] for c in classes},
        "recall": {c: per_class[c]["recall"] for c in classes},
        "f1": {c: per_class[c]["f1"] for c in classes},
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "support": {c: per_class[c]["support"] for c in classes},
        "n_samples": n,
        "accuracy": round(accuracy, 4),
    }


def _evaluate_sentiment_on_eval_set(
    analyzer: SentimentIntensityAnalyzer,
    label_store=None,
) -> Dict[str, Any]:
    """
    Run the (re)trained sentiment model against the held-out eval split.

    If *label_store* is provided it is used directly; otherwise a temporary
    in-memory store is populated from the seed file on disk.

    Returns a metrics dict (empty if no eval labels are available).
    """
    try:
        from src.ml.labels import LabelStore

        if label_store is None:
            # Spin up an in-memory SQLite store and seed it
            store = LabelStore("sqlite:///:memory:")
            if _SEED_LABELS_PATH.exists():
                store.load_seed_file(_SEED_LABELS_PATH)
                logger.info(
                    "Loaded seed labels from %s for evaluation", _SEED_LABELS_PATH
                )
            else:
                logger.warning(
                    "No eval label store and no seed file at %s — skipping F1 evaluation",
                    _SEED_LABELS_PATH,
                )
                return {}
        else:
            store = label_store

        eval_rows = store.get_split("eval")
        if not eval_rows:
            logger.warning("Eval split is empty — skipping F1 evaluation")
            return {}

        y_true: List[str] = []
        y_pred: List[str] = []

        for row in eval_rows:
            compound = analyzer.polarity_scores(row.text).get("compound", 0.0)
            predicted = _score_to_label(compound)
            y_true.append(row.label)
            y_pred.append(predicted)

        metrics = _compute_classification_metrics(y_true, y_pred)
        logger.info(
            "Sentiment eval — n=%d  accuracy=%.3f  macro_f1=%.3f  "
            "macro_precision=%.3f  macro_recall=%.3f",
            metrics["n_samples"],
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["macro_precision"],
            metrics["macro_recall"],
        )
        return metrics

    except Exception as exc:
        logger.warning("Sentiment eval against ground-truth failed: %s", exc, exc_info=True)
        return {}


# ---------------------------------------------------------------------------
# Price predictor retraining
# ---------------------------------------------------------------------------

def _fetch_training_data(db_session=None) -> pd.DataFrame:
    """
    Fetch recent feature data for the price predictor.

    In production this queries the feature store; falls back to a
    synthetic dataset so the pipeline never hard-fails in CI/dev.
    """
    if db_session is not None:
        try:
            from src.ml.feature_store import FeatureStore
            store = FeatureStore(db_session)
            df = store.get_features_for_asset("XLM", "30d")
            if not df.empty and len(df) >= 20:
                # Create a simple target: next-period sentiment shift
                df["target"] = df["sentiment_score"].shift(-1)
                df.dropna(inplace=True)
                logger.info(f"Fetched {len(df)} rows from feature store for retraining")
                return df
        except Exception as exc:
            logger.warning(f"Feature store unavailable, using synthetic data: {exc}")

    # Synthetic fallback — keeps the pipeline runnable without a live DB
    import numpy as np
    rng = np.random.default_rng(seed=int(datetime.utcnow().timestamp()) % 10_000)
    n = 200
    df = pd.DataFrame({
        "sentiment_score": rng.uniform(-1, 1, n),
        "volume": rng.uniform(1_000, 100_000, n),
        "volatility": rng.uniform(0, 0.5, n),
        "target": rng.uniform(-1, 1, n),
    })
    logger.info("Using synthetic training data (no live DB session provided)")
    return df


def _build_price_predictor(db_session=None) -> Tuple[PricePredictor, Dict[str, Any]]:
    """
    Retrain the PricePredictor on fresh data.

    Returns:
        (predictor, metrics_dict)
    """
    df = _fetch_training_data(db_session)
    predictor = PricePredictor(model_name="linear_regression")
    metrics = predictor.fit(df, target_column="target")
    logger.info(f"PricePredictor retrained: {metrics}")
    return predictor, metrics


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_retraining(
    db_session=None,
    force: bool = False,
    label_store=None,
) -> Dict[str, Any]:
    """
    Full retraining run: train → evaluate → version → promote.

    Args:
        db_session:   Optional SQLAlchemy session for the feature store.
        force:        Skip quality gates and always promote.
        label_store:  Optional LabelStore instance used for eval-set F1
                      computation.  If None, a temporary in-memory store
                      seeded from disk is used (see _evaluate_sentiment_on_eval_set).

    Returns:
        A result dict with versions, metrics, and status.
    """
    global _last_run

    if not _retrain_lock.acquire(blocking=False):
        logger.warning("Retraining already in progress, skipping this trigger")
        return {"status": "skipped", "reason": "already_running"}

    started_at = datetime.utcnow()
    result: Dict[str, Any] = {
        "status": "started",
        "started_at": started_at.isoformat(),
        "models": {},
    }

    try:
        logger.info("=" * 60)
        logger.info("Automated Model Retraining Pipeline — START")
        logger.info(f"Timestamp: {started_at.isoformat()}")

        # ── 1. Sentiment model ──────────────────────────────────────────────
        logger.info("Step 1: Retraining sentiment model …")
        with MODEL_RETRAINING_DURATION.labels(model_type="sentiment").time():
            sentiment_model, sentiment_metrics = _build_sentiment_model()

        # ── 1a. Evaluate against held-out ground-truth labels ───────────────
        logger.info("Step 1a: Evaluating sentiment model against held-out eval set …")
        eval_metrics = _evaluate_sentiment_on_eval_set(sentiment_model, label_store)
        if eval_metrics:
            sentiment_metrics["eval"] = eval_metrics
            logger.info(
                "Eval metrics — accuracy=%.3f  macro_f1=%.3f  "
                "macro_precision=%.3f  macro_recall=%.3f",
                eval_metrics.get("accuracy", 0.0),
                eval_metrics.get("macro_f1", 0.0),
                eval_metrics.get("macro_precision", 0.0),
                eval_metrics.get("macro_recall", 0.0),
            )
        else:
            logger.warning("No eval metrics available — F1 gate will not apply")

        # ── 1b. Quality gate ────────────────────────────────────────────────
        passes_coverage = (
            force
            or sentiment_metrics["coverage_ratio"] >= _MIN_SENTIMENT_COVERAGE
        )
        macro_f1 = (eval_metrics or {}).get("macro_f1", None)
        passes_f1 = (
            force
            or macro_f1 is None  # no eval data → gate not applicable
            or macro_f1 >= _MIN_SENTIMENT_F1
        )
        passes_sentiment_gate = passes_coverage and passes_f1

        if passes_sentiment_gate:
            s_version = save_model("sentiment", sentiment_model)
            promote_model("sentiment", s_version)
            MODEL_RETRAINING_TOTAL.labels(model_type="sentiment", status="success").inc()
            result["models"]["sentiment"] = {
                "version": s_version,
                "metrics": sentiment_metrics,
                "promoted": True,
            }
            logger.info(f"Sentiment model promoted: {s_version}")
        else:
            reasons = []
            if not passes_coverage:
                reasons.append(
                    f"coverage_ratio={sentiment_metrics['coverage_ratio']:.4f} "
                    f"< min={_MIN_SENTIMENT_COVERAGE}"
                )
            if not passes_f1:
                reasons.append(
                    f"macro_f1={macro_f1:.4f} < min={_MIN_SENTIMENT_F1}"
                )
            MODEL_RETRAINING_TOTAL.labels(model_type="sentiment", status="failed").inc()
            result["models"]["sentiment"] = {
                "metrics": sentiment_metrics,
                "promoted": False,
                "reason": "quality_gate_failed",
                "gate_failures": reasons,
            }
            logger.warning(
                "Sentiment model did NOT pass quality gate — skipping promotion. "
                "Reasons: %s",
                "; ".join(reasons),
            )

        # ── 2. Price predictor ──────────────────────────────────────────────
        logger.info("Step 2: Retraining price predictor …")
        with MODEL_RETRAINING_DURATION.labels(model_type="price_predictor").time():
            price_model, price_metrics = _build_price_predictor(db_session)

        passes_price_gate = force or price_metrics.get("r2", -999) >= _MIN_PRICE_R2

        if passes_price_gate:
            p_version = save_model("price_predictor", price_model)
            promote_model("price_predictor", p_version)
            MODEL_RETRAINING_TOTAL.labels(model_type="price_predictor", status="success").inc()
            result["models"]["price_predictor"] = {
                "version": p_version,
                "metrics": price_metrics,
                "promoted": True,
            }
            logger.info(f"PricePredictor promoted: {p_version}")
        else:
            MODEL_RETRAINING_TOTAL.labels(model_type="price_predictor", status="failed").inc()
            result["models"]["price_predictor"] = {
                "metrics": price_metrics,
                "promoted": False,
                "reason": "quality_gate_failed",
            }
            logger.warning("PricePredictor did NOT pass quality gate — skipping promotion")

        # ── 3. Finalise ─────────────────────────────────────────────────────
        finished_at = datetime.utcnow()
        result.update(
            {
                "status": "completed",
                "finished_at": finished_at.isoformat(),
                "duration_seconds": (finished_at - started_at).total_seconds(),
                "registry": get_registry_status(),
            }
        )

        JOBS_RUN_TOTAL.inc()
        logger.info("Automated Model Retraining Pipeline — DONE")
        logger.info("=" * 60)

    except Exception as exc:
        result.update(
            {
                "status": "failed",
                "error": str(exc),
                "finished_at": datetime.utcnow().isoformat(),
            }
        )
        logger.error(f"Retraining pipeline failed: {exc}", exc_info=True)

    finally:
        _last_run = result
        _retrain_lock.release()

    return result


def get_last_run_status() -> Dict[str, Any]:
    """Return metadata from the most recent retraining run."""
    return _last_run or {"status": "never_run"}
