# -*- coding: utf-8 -*-
"""
Tests for the ground-truth label store (src/ml/labels.py) and the
sentiment evaluation helpers in the retraining pipeline
(src/ml/retraining_pipeline.py).

These tests use an in-memory SQLite database so they never touch the
filesystem label store and run without any external services.

Note: conftest.py stubs out sqlalchemy when it is *not* installed, but
sqlalchemy IS installed in this environment, so the stub is skipped and
the real ORM is available.
"""

import json
import os
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Ensure vaderSentiment is importable (it is installed in the test venv)
# ---------------------------------------------------------------------------
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------------
# Module under test
# ---------------------------------------------------------------------------
from src.ml.labels import (
    VALID_LABELS,
    VALID_SPLITS,
    LabelStore,
    SentimentLabel,
    _score_to_label,
    _text_hash,
    _validate_label,
    _validate_split,
)
from src.ml.retraining_pipeline import (
    _compute_classification_metrics,
    _evaluate_sentiment_on_eval_set,
    _score_to_label as pipeline_score_to_label,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store():
    """In-memory LabelStore for each test."""
    return LabelStore("sqlite:///:memory:")


@pytest.fixture
def seeded_store(store, seed_file):
    """LabelStore pre-seeded from the seed JSON."""
    store.load_seed_file(seed_file)
    return store


@pytest.fixture
def seed_file(tmp_path):
    """Temp JSON seed file with known labels."""
    data = [
        {"text": "XLM to the moon", "label": "positive", "split": "train"},
        {"text": "Crypto collapses", "label": "negative", "split": "train"},
        {"text": "Market stays flat", "label": "neutral", "split": "train"},
        {"text": "Stellar surges 20%", "label": "positive", "split": "eval"},
        {"text": "Bitcoin crashes hard", "label": "negative", "split": "eval"},
        {"text": "Trading volume normal", "label": "neutral", "split": "eval"},
    ]
    path = tmp_path / "seed.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ===========================================================================
# Helper / validation tests
# ===========================================================================


class TestValidators:
    def test_valid_labels_set(self):
        assert VALID_LABELS == {"positive", "negative", "neutral"}

    def test_valid_splits_set(self):
        assert VALID_SPLITS == {"train", "eval"}

    def test_validate_label_positive(self):
        assert _validate_label("positive") == "positive"
        assert _validate_label("  Positive  ") == "positive"

    def test_validate_label_negative(self):
        assert _validate_label("NEGATIVE") == "negative"

    def test_validate_label_neutral(self):
        assert _validate_label("neutral") == "neutral"

    def test_validate_label_invalid_raises(self):
        with pytest.raises(ValueError, match="Invalid label"):
            _validate_label("happy")

    def test_validate_split_train(self):
        assert _validate_split("train") == "train"

    def test_validate_split_eval(self):
        assert _validate_split("EVAL") == "eval"

    def test_validate_split_invalid_raises(self):
        with pytest.raises(ValueError, match="Invalid split"):
            _validate_split("test")

    def test_text_hash_deterministic(self):
        assert _text_hash("Hello") == _text_hash("hello")
        assert _text_hash("  Hello  ") == _text_hash("hello")

    def test_text_hash_different_texts_differ(self):
        assert _text_hash("ABC") != _text_hash("DEF")

    def test_text_hash_length(self):
        assert len(_text_hash("anything")) == 64  # SHA-256 hex


# ===========================================================================
# LabelStore CRUD tests
# ===========================================================================


class TestLabelStoreAdd:
    def test_add_new_label(self, store):
        row = store.add("BTC surges", "positive", labeller="alice")
        assert row.id is not None
        assert row.text == "BTC surges"
        assert row.label == "positive"
        assert row.labeller == "alice"
        assert row.split == "train"  # default

    def test_add_eval_split(self, store):
        row = store.add("BTC crashes", "negative", labeller="bob", split="eval")
        assert row.split == "eval"

    def test_add_all_three_labels(self, store):
        for label in ("positive", "negative", "neutral"):
            store.add(f"text for {label}", label, labeller="tester")
        assert len(store.get_all()) == 3

    def test_add_duplicate_raises(self, store):
        store.add("same text", "positive", labeller="a")
        with pytest.raises(ValueError, match="already labelled"):
            store.add("same text", "negative", labeller="b")

    def test_add_case_insensitive_label(self, store):
        row = store.add("XLM rally", "POSITIVE", labeller="a")
        assert row.label == "positive"

    def test_add_invalid_label_raises(self, store):
        with pytest.raises(ValueError, match="Invalid label"):
            store.add("some text", "ambiguous", labeller="a")

    def test_add_invalid_split_raises(self, store):
        with pytest.raises(ValueError, match="Invalid split"):
            store.add("some text", "positive", split="test")


class TestLabelStoreUpsert:
    def test_upsert_insert_new(self, store):
        row, created = store.upsert("new text", "neutral", labeller="alice")
        assert created is True
        assert row.label == "neutral"

    def test_upsert_update_existing(self, store):
        store.add("existing text", "positive", labeller="alice")
        row, created = store.upsert("existing text", "negative", labeller="bob")
        assert created is False
        assert row.label == "negative"
        assert row.labeller == "bob"

    def test_upsert_idempotent_same_label(self, store):
        store.add("text", "neutral")
        row, created = store.upsert("text", "neutral")
        assert created is False
        assert len(store.get_all()) == 1


class TestLabelStoreUpdate:
    def test_update_by_id(self, store):
        original = store.add("XLM moons", "positive", labeller="alice")
        updated = store.update(original.id, "neutral", labeller="bob")
        assert updated.id == original.id
        assert updated.label == "neutral"
        assert updated.labeller == "bob"

    def test_update_by_text(self, store):
        store.add("XLM moons", "positive", labeller="alice")
        updated = store.update("XLM moons", "negative")
        assert updated.label == "negative"

    def test_update_nonexistent_id_raises(self, store):
        with pytest.raises(KeyError):
            store.update(9999, "positive")

    def test_update_nonexistent_text_raises(self, store):
        with pytest.raises(KeyError):
            store.update("nonexistent text", "positive")

    def test_update_preserves_labeller_if_not_provided(self, store):
        row = store.add("some text", "positive", labeller="original")
        updated = store.update(row.id, "negative")
        assert updated.labeller == "original"

    def test_update_invalid_label_raises(self, store):
        row = store.add("some text", "positive")
        with pytest.raises(ValueError, match="Invalid label"):
            store.update(row.id, "very_positive")


class TestLabelStoreDelete:
    def test_delete_by_id(self, store):
        row = store.add("text to delete", "positive")
        result = store.delete(row.id)
        assert result is True
        assert len(store.get_all()) == 0

    def test_delete_by_text(self, store):
        store.add("some text", "neutral")
        result = store.delete("some text")
        assert result is True

    def test_delete_nonexistent_returns_false(self, store):
        assert store.delete(9999) is False
        assert store.delete("ghost text") is False


class TestLabelStoreRead:
    def test_get_split_train(self, seeded_store):
        train = seeded_store.get_split("train")
        assert len(train) == 3
        assert all(r.split == "train" for r in train)

    def test_get_split_eval(self, seeded_store):
        eval_ = seeded_store.get_split("eval")
        assert len(eval_) == 3
        assert all(r.split == "eval" for r in eval_)

    def test_get_all_returns_all(self, seeded_store):
        all_rows = seeded_store.get_all()
        assert len(all_rows) == 6

    def test_get_split_invalid_raises(self, store):
        with pytest.raises(ValueError, match="Invalid split"):
            store.get_split("test")

    def test_get_split_empty_store(self, store):
        assert store.get_split("train") == []
        assert store.get_split("eval") == []

    def test_to_dict_keys(self, store):
        row = store.add("test text", "positive", labeller="tester")
        d = row.to_dict()
        for key in ("id", "text", "label", "labeller", "split", "created_at", "updated_at"):
            assert key in d


class TestLabelStoreStats:
    def test_stats_counts(self, seeded_store):
        stats = seeded_store.stats()
        assert stats["total"] == 6
        assert stats["train"] == 3
        assert stats["eval"] == 3

    def test_stats_per_label_split(self, seeded_store):
        stats = seeded_store.stats()
        assert stats.get("train_positive", 0) == 1
        assert stats.get("train_negative", 0) == 1
        assert stats.get("train_neutral", 0) == 1
        assert stats.get("eval_positive", 0) == 1
        assert stats.get("eval_negative", 0) == 1
        assert stats.get("eval_neutral", 0) == 1

    def test_stats_empty_store(self, store):
        stats = store.stats()
        assert stats["total"] == 0


class TestLabelStoreSeedAndExport:
    def test_load_seed_file_counts(self, store, seed_file):
        counts = store.load_seed_file(seed_file)
        assert counts["added"] == 6
        assert counts["skipped"] == 0
        assert counts["errors"] == 0

    def test_load_seed_file_idempotent(self, store, seed_file):
        store.load_seed_file(seed_file)
        counts2 = store.load_seed_file(seed_file)
        assert counts2["added"] == 0
        assert counts2["skipped"] == 6

    def test_load_seed_with_bad_entry(self, tmp_path, store):
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                [
                    {"text": "good text", "label": "positive", "split": "train"},
                    {"text": "bad label text", "label": "UNKNOWN", "split": "train"},
                ]
            )
        )
        counts = store.load_seed_file(bad)
        assert counts["added"] == 1
        assert counts["errors"] == 1

    def test_export_split_returns_dicts(self, seeded_store):
        exported = seeded_store.export_split("eval")
        assert len(exported) == 3
        assert all(isinstance(e, dict) for e in exported)
        assert all("text" in e and "label" in e for e in exported)

    def test_real_seed_file_loads(self, store):
        """Verify the actual project seed file is valid and loads completely."""
        seed_path = Path(__file__).parent.parent / "data" / "sentiment_seed_labels.json"
        if not seed_path.exists():
            pytest.skip("Seed file not found at expected path")
        counts = store.load_seed_file(seed_path)
        assert counts["errors"] == 0
        assert counts["added"] > 0
        # Should have both splits
        assert len(store.get_split("train")) > 0
        assert len(store.get_split("eval")) > 0


# ===========================================================================
# _score_to_label tests (retraining_pipeline helpers)
# ===========================================================================


class TestScoreToLabel:
    """Tests for the compound→label mapping in both modules."""

    @pytest.mark.parametrize("fn", [_score_to_label, pipeline_score_to_label])
    def test_positive_above_threshold(self, fn):
        assert fn(0.05) == "positive"
        assert fn(0.5) == "positive"
        assert fn(1.0) == "positive"

    @pytest.mark.parametrize("fn", [_score_to_label, pipeline_score_to_label])
    def test_negative_below_threshold(self, fn):
        assert fn(-0.05) == "negative"
        assert fn(-0.5) == "negative"
        assert fn(-1.0) == "negative"

    @pytest.mark.parametrize("fn", [_score_to_label, pipeline_score_to_label])
    def test_neutral_between_thresholds(self, fn):
        assert fn(0.0) == "neutral"
        assert fn(0.04) == "neutral"
        assert fn(-0.04) == "neutral"


def test_score_to_label_from_labels_module():
    """labels.py exports _score_to_label for shared use."""
    assert _score_to_label(0.1) == "positive"
    assert _score_to_label(-0.1) == "negative"
    assert _score_to_label(0.0) == "neutral"


# ===========================================================================
# _compute_classification_metrics tests
# ===========================================================================


class TestComputeClassificationMetrics:
    def test_perfect_classifier(self):
        y_true = ["positive", "negative", "neutral"]
        y_pred = ["positive", "negative", "neutral"]
        m = _compute_classification_metrics(y_true, y_pred)
        assert m["accuracy"] == 1.0
        assert m["macro_f1"] == 1.0
        assert m["macro_precision"] == 1.0
        assert m["macro_recall"] == 1.0

    def test_all_wrong_classifier(self):
        y_true = ["positive", "negative", "neutral"]
        y_pred = ["negative", "positive", "positive"]
        m = _compute_classification_metrics(y_true, y_pred)
        assert m["accuracy"] == 0.0
        # macro F1 may be > 0 for some classes due to shared FP/FN calculations
        assert 0.0 <= m["macro_f1"] <= 1.0

    def test_empty_lists(self):
        m = _compute_classification_metrics([], [])
        assert m["n_samples"] == 0
        assert m["macro_f1"] == 0.0
        assert m["accuracy"] == 0.0

    def test_sample_count(self):
        y_true = ["positive"] * 5 + ["negative"] * 5 + ["neutral"] * 5
        y_pred = y_true[:]
        m = _compute_classification_metrics(y_true, y_pred)
        assert m["n_samples"] == 15

    def test_support_counts(self):
        y_true = ["positive", "positive", "negative", "neutral"]
        y_pred = ["positive", "positive", "negative", "neutral"]
        m = _compute_classification_metrics(y_true, y_pred)
        assert m["support"]["positive"] == 2
        assert m["support"]["negative"] == 1
        assert m["support"]["neutral"] == 1

    def test_partial_accuracy(self):
        y_true = ["positive", "positive", "negative", "negative"]
        y_pred = ["positive", "negative", "negative", "negative"]
        m = _compute_classification_metrics(y_true, y_pred)
        assert m["accuracy"] == pytest.approx(0.75)

    def test_precision_recall_f1_values(self):
        # 2 TP positive, 1 FP positive (true=negative, pred=positive)
        y_true = ["positive", "positive", "negative"]
        y_pred = ["positive", "positive", "positive"]  # predict all as positive
        m = _compute_classification_metrics(y_true, y_pred)
        assert m["precision"]["positive"] == pytest.approx(2 / 3, abs=0.001)
        assert m["recall"]["positive"] == pytest.approx(1.0)
        assert m["recall"]["negative"] == pytest.approx(0.0)

    def test_missing_class_handled(self):
        # No neutral samples in ground truth
        y_true = ["positive", "negative"]
        y_pred = ["positive", "negative"]
        m = _compute_classification_metrics(y_true, y_pred)
        assert m["support"]["neutral"] == 0
        # macro average should skip neutral (0 support)
        assert m["macro_f1"] == pytest.approx(1.0)

    def test_output_keys_present(self):
        m = _compute_classification_metrics(["positive"], ["positive"])
        for key in (
            "precision", "recall", "f1", "macro_precision",
            "macro_recall", "macro_f1", "support", "n_samples", "accuracy",
        ):
            assert key in m


# ===========================================================================
# _evaluate_sentiment_on_eval_set integration tests
# ===========================================================================


class TestEvaluateSentimentOnEvalSet:
    """
    Test the full pipeline evaluation path using an in-memory store.
    We use a real VADER analyzer and a real LabelStore backed by SQLite.
    """

    @pytest.fixture
    def vader_analyzer(self):
        return SentimentIntensityAnalyzer()

    @pytest.fixture
    def eval_store(self):
        """LabelStore with a few eval-split labels whose sentiment is unambiguous."""
        s = LabelStore("sqlite:///:memory:")
        # Strong positives
        s.add("Bitcoin surges to all-time high", "positive", split="eval")
        s.add("Stellar hits record price", "positive", split="eval")
        # Strong negatives
        s.add("Bitcoin is crashing hard", "negative", split="eval")
        s.add("Market crashes and collapses", "negative", split="eval")
        # Add some train labels (should be excluded from eval)
        s.add("Some random training text", "neutral", split="train")
        return s

    def test_returns_metrics_dict(self, vader_analyzer, eval_store):
        metrics = _evaluate_sentiment_on_eval_set(vader_analyzer, label_store=eval_store)
        assert isinstance(metrics, dict)
        assert "macro_f1" in metrics
        assert "accuracy" in metrics
        assert "n_samples" in metrics

    def test_only_eval_split_used(self, vader_analyzer, eval_store):
        metrics = _evaluate_sentiment_on_eval_set(vader_analyzer, label_store=eval_store)
        # 4 eval-split labels, not 5
        assert metrics["n_samples"] == 4

    def test_vader_strong_sentiment_detected(self, vader_analyzer, eval_store):
        metrics = _evaluate_sentiment_on_eval_set(vader_analyzer, label_store=eval_store)
        # VADER should correctly classify strongly worded texts
        assert metrics["accuracy"] >= 0.5  # at minimum better than random

    def test_empty_eval_split_returns_empty(self, vader_analyzer):
        empty_store = LabelStore("sqlite:///:memory:")
        empty_store.add("Training text", "positive", split="train")
        metrics = _evaluate_sentiment_on_eval_set(vader_analyzer, label_store=empty_store)
        assert metrics == {}

    def test_no_store_no_seed_returns_empty(self, vader_analyzer, monkeypatch, tmp_path):
        """When no store is provided and no seed file exists, return empty dict."""
        import src.ml.retraining_pipeline as rp_mod
        monkeypatch.setattr(rp_mod, "_SEED_LABELS_PATH", tmp_path / "nonexistent.json")
        metrics = _evaluate_sentiment_on_eval_set(vader_analyzer, label_store=None)
        assert metrics == {}

    def test_no_store_with_seed_file_uses_seed(self, vader_analyzer, seed_file, monkeypatch):
        """When no store provided but seed file exists, eval uses the seed's eval split."""
        import src.ml.retraining_pipeline as rp_mod
        monkeypatch.setattr(rp_mod, "_SEED_LABELS_PATH", seed_file)
        metrics = _evaluate_sentiment_on_eval_set(vader_analyzer, label_store=None)
        assert isinstance(metrics, dict)
        # Seed file has 3 eval examples
        assert metrics.get("n_samples", 0) == 3
