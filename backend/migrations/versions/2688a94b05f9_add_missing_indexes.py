"""add missing indexes

Revision ID: 2688a94b05f9
Revises: 8c6fd0a40d1a
Create Date: 2026-12-14 02:14:12.417064
"""

from __future__ import annotations

from alembic import op

# revision identifiers, used by Alembic.
revision = "2688a94b05f9"
down_revision = "8c6fd0a40d1a"
branch_labels = None
depends_on = None

INDEXES = [
    ("artifact_shares", "created_at"),
    ("artifacts", "operator_params_hash"),
    ("dataset_versions", "created_at"),
    ("dataset_versions", "dataset_id"),
    ("dataset_versions", "is_deleted"),
    ("dataset_versions", "owner_id"),
    ("external_connections", "created_at"),
    ("external_connections", "is_deleted"),
    ("external_connections", "owner_id"),
]


def upgrade() -> None:
    for table, column in INDEXES:
        op.create_index(f"ix_{table}_{column}", table, [column], if_not_exists=True)


def downgrade() -> None:
    for table, column in reversed(INDEXES):
        op.drop_index(f"ix_{table}_{column}", table_name=table, if_exists=True)
