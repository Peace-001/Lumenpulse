"""Add sentiment_labels table

Revision ID: 009
Revises: 008
Create Date: 2026-08-29 14:51:00.000000

Ground-truth label store for sentiment evaluation (Issue #1241).
Persists human-labelled text/sentiment pairs so the retraining
pipeline can report precision, recall, and F1 against a held-out
evaluation split.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers
revision: str = "009"
down_revision: Union[str, None] = "008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "sentiment_labels",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True, nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("text_hash", sa.String(64), nullable=False),
        sa.Column("label", sa.String(20), nullable=False),
        sa.Column("labeller", sa.String(255), nullable=False),
        sa.Column("split", sa.String(10), nullable=False, server_default="train"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
    )

    # Indexes for efficient lookup
    op.create_index(
        "ix_sentiment_labels_text_hash",
        "sentiment_labels",
        ["text_hash"],
        unique=False,
    )
    op.create_index(
        "ix_sentiment_labels_label",
        "sentiment_labels",
        ["label"],
        unique=False,
    )
    op.create_index(
        "ix_sentiment_labels_split",
        "sentiment_labels",
        ["split"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_sentiment_labels_split", table_name="sentiment_labels")
    op.drop_index("ix_sentiment_labels_label", table_name="sentiment_labels")
    op.drop_index("ix_sentiment_labels_text_hash", table_name="sentiment_labels")
    op.drop_table("sentiment_labels")
