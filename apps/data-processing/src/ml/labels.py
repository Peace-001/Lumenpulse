# -*- coding: utf-8 -*-
"""
Ground-truth label store for sentiment evaluation (Issue #1241).

Persists human-labelled text/sentiment pairs in a SQLite (or any SQLAlchemy)
database so the retraining pipeline can compute precision, recall, and F1
against a held-out evaluation split.

Schema
------
SentimentLabel
  id          INTEGER  PK
  text        TEXT     NOT NULL
  label       TEXT     NOT NULL   -- "positive" | "negative" | "neutral"
  labeller    TEXT     NOT NULL
  split       TEXT     NOT NULL   -- "train" | "eval"
  created_at  DATETIME NOT NULL
  updated_at  DATETIME NOT NULL

Label values are validated to one of: positive, negative, neutral.
Split values: "train" (default) | "eval" (held-out, never used for training).
"""

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    String,
    Text,
    create_engine,
    inspect,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.sql import func

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_LABELS = frozenset({"positive", "negative", "neutral"})
VALID_SPLITS = frozenset({"train", "eval"})

# Default SQLite path — can be overridden via SENTIMENT_LABELS_DB env var
_DEFAULT_DB_PATH = Path(
    os.getenv("SENTIMENT_LABELS_DB", "./data/sentiment_labels.db")
)

_Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM model
# ---------------------------------------------------------------------------


class SentimentLabel(_Base):
    """Persisted ground-truth label for a piece of text."""

    __tablename__ = "sentiment_labels"

    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    text_hash = Column(String(64), nullable=False, index=True)  # SHA-256 hex
    label = Column(String(20), nullable=False, index=True)
    labeller = Column(String(255), nullable=False)
    split = Column(String(10), nullable=False, default="train", index=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "text_hash": self.text_hash,
            "label": self.label,
            "labeller": self.labeller,
            "split": self.split,
            "created_at": (
                self.created_at.isoformat() if self.created_at else None
            ),
            "updated_at": (
                self.updated_at.isoformat() if self.updated_at else None
            ),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _text_hash(text: str) -> str:
    """SHA-256 hex digest of the normalised text."""
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


def _score_to_label(compound: float) -> str:
    """
    Convert a VADER compound score to a three-class sentiment label.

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


def _validate_label(label: str) -> str:
    lv = label.strip().lower()
    if lv not in VALID_LABELS:
        raise ValueError(
            f"Invalid label {label!r}. Must be one of: {sorted(VALID_LABELS)}"
        )
    return lv


def _validate_split(split: str) -> str:
    sv = split.strip().lower()
    if sv not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split {split!r}. Must be one of: {sorted(VALID_SPLITS)}"
        )
    return sv


# ---------------------------------------------------------------------------
# LabelStore
# ---------------------------------------------------------------------------


class LabelStore:
    """
    CRUD interface for the ground-truth label store.

    Usage
    -----
    store = LabelStore()          # uses SQLite at ./data/sentiment_labels.db
    store = LabelStore("postgresql://user:pass@host/db")
    store.add("XLM surges 20%", "positive", labeller="alice")
    store.add("Market crashes", "negative", labeller="alice", split="eval")
    labels = store.get_split("eval")
    """

    def __init__(self, db_url: Optional[str] = None) -> None:
        if db_url is None:
            _DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            db_url = f"sqlite:///{_DEFAULT_DB_PATH}"
        self._engine = create_engine(db_url, echo=False, future=True)
        _Base.metadata.create_all(self._engine)
        self._Session = sessionmaker(bind=self._engine, autocommit=False, autoflush=False)
        logger.info("LabelStore initialised: %s", db_url)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add(
        self,
        text: str,
        label: str,
        *,
        labeller: str = "unknown",
        split: str = "train",
    ) -> SentimentLabel:
        """
        Add a new labelled example.  Raises ValueError on duplicate text
        (same normalised text already exists in the store).
        """
        label = _validate_label(label)
        split = _validate_split(split)
        th = _text_hash(text)

        with self._Session() as session:
            existing = (
                session.query(SentimentLabel)
                .filter(SentimentLabel.text_hash == th)
                .first()
            )
            if existing is not None:
                raise ValueError(
                    f"Text already labelled (id={existing.id}). "
                    "Use update() to change the label."
                )

            row = SentimentLabel(
                text=text.strip(),
                text_hash=th,
                label=label,
                labeller=labeller,
                split=split,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            logger.debug("Added label id=%d split=%s label=%s", row.id, split, label)
            return row

    def upsert(
        self,
        text: str,
        label: str,
        *,
        labeller: str = "unknown",
        split: str = "train",
    ) -> Tuple[SentimentLabel, bool]:
        """
        Add a label if text is new, or update if it already exists.

        Returns (row, created) where created is True when a new row was inserted.
        """
        label = _validate_label(label)
        split = _validate_split(split)
        th = _text_hash(text)

        with self._Session() as session:
            existing = (
                session.query(SentimentLabel)
                .filter(SentimentLabel.text_hash == th)
                .first()
            )
            if existing is not None:
                existing.label = label
                existing.labeller = labeller
                existing.split = split
                existing.updated_at = datetime.now(timezone.utc)
                session.commit()
                session.refresh(existing)
                return existing, False

            row = SentimentLabel(
                text=text.strip(),
                text_hash=th,
                label=label,
                labeller=labeller,
                split=split,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return row, True

    def update(
        self,
        text_or_id,
        label: str,
        *,
        labeller: Optional[str] = None,
    ) -> SentimentLabel:
        """
        Correct an existing label.  Looks up by integer id or by text.
        """
        label = _validate_label(label)

        with self._Session() as session:
            if isinstance(text_or_id, int):
                row = session.query(SentimentLabel).filter(
                    SentimentLabel.id == text_or_id
                ).first()
            else:
                th = _text_hash(str(text_or_id))
                row = session.query(SentimentLabel).filter(
                    SentimentLabel.text_hash == th
                ).first()

            if row is None:
                raise KeyError(f"No label found for {text_or_id!r}")

            row.label = label
            row.updated_at = datetime.now(timezone.utc)
            if labeller is not None:
                row.labeller = labeller
            session.commit()
            session.refresh(row)
            logger.debug("Updated label id=%d → %s", row.id, label)
            return row

    def delete(self, text_or_id) -> bool:
        """Remove a label by id or text.  Returns True if deleted."""
        with self._Session() as session:
            if isinstance(text_or_id, int):
                row = session.query(SentimentLabel).filter(
                    SentimentLabel.id == text_or_id
                ).first()
            else:
                th = _text_hash(str(text_or_id))
                row = session.query(SentimentLabel).filter(
                    SentimentLabel.text_hash == th
                ).first()

            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_split(self, split: str) -> List[SentimentLabel]:
        """Return all labels for the given split ("train" or "eval")."""
        split = _validate_split(split)
        with self._Session() as session:
            rows = (
                session.query(SentimentLabel)
                .filter(SentimentLabel.split == split)
                .order_by(SentimentLabel.id)
                .all()
            )
            # Detach from session so callers can use the objects freely
            session.expunge_all()
            return rows

    def get_all(self) -> List[SentimentLabel]:
        """Return every stored label."""
        with self._Session() as session:
            rows = (
                session.query(SentimentLabel).order_by(SentimentLabel.id).all()
            )
            session.expunge_all()
            return rows

    def stats(self) -> Dict[str, int]:
        """Counts by split and label."""
        with self._Session() as session:
            rows = session.query(SentimentLabel).all()
            result: Dict[str, int] = {"total": len(rows), "train": 0, "eval": 0}
            for r in rows:
                result[r.split] = result.get(r.split, 0) + 1
                key = f"{r.split}_{r.label}"
                result[key] = result.get(key, 0) + 1
            return result

    # ------------------------------------------------------------------
    # Seed / export helpers
    # ------------------------------------------------------------------

    def load_seed_file(
        self,
        path: str | Path,
        *,
        labeller: str = "seed",
        skip_existing: bool = True,
    ) -> Dict[str, int]:
        """
        Load labels from a JSON seed file.

        The file must be a JSON array of objects:
          [{"text": "...", "label": "...", "split": "train|eval"}, ...]

        Returns a dict with keys "added", "skipped", "errors".
        """
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            items = json.load(fh)

        counts: Dict[str, int] = {"added": 0, "skipped": 0, "errors": 0}
        for item in items:
            try:
                text = item["text"]
                label = item["label"]
                split = item.get("split", "train")
                item_labeller = item.get("labeller", labeller)
                _, created = self.upsert(
                    text, label, labeller=item_labeller, split=split
                )
                if created:
                    counts["added"] += 1
                else:
                    if skip_existing:
                        counts["skipped"] += 1
                    else:
                        counts["added"] += 1
            except Exception as exc:
                logger.warning("Seed item error: %s — %s", item.get("text", "?")[:60], exc)
                counts["errors"] += 1

        logger.info(
            "Seed load complete: added=%d skipped=%d errors=%d",
            counts["added"],
            counts["skipped"],
            counts["errors"],
        )
        return counts

    def export_split(self, split: str) -> List[dict]:
        """Return a serialisable list of dicts for the given split."""
        return [r.to_dict() for r in self.get_split(split)]
