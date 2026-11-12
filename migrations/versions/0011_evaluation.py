"""golden sets and evaluation runs

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-12 10:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""

    op.create_table(
        "golden_sets",
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name=op.f("fk_golden_sets_workspace_id_workspaces"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_golden_sets")),
        sa.UniqueConstraint("workspace_id", "name", name=op.f("uq_golden_sets_workspace_id")),
    )
    op.create_index(op.f("ix_golden_sets_workspace_id"), "golden_sets", ["workspace_id"])
    op.create_table(
        "golden_items",
        sa.Column("set_id", sa.Uuid(), nullable=False),
        sa.Column("ref", sa.String(length=64), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.Column("answerable", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("reference", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("tag", sa.String(length=40), server_default=sa.text("''"), nullable=False),
        sa.Column("source", sa.String(length=16), server_default=sa.text("'hand'"), nullable=False),
        sa.Column("reviewed", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("smoke", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("message_id", sa.Uuid(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["message_id"],
            ["messages.id"],
            name=op.f("fk_golden_items_message_id_messages"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["set_id"],
            ["golden_sets.id"],
            name=op.f("fk_golden_items_set_id_golden_sets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_golden_items")),
        sa.UniqueConstraint("set_id", "ref", name=op.f("uq_golden_items_set_id")),
    )
    op.create_index(op.f("ix_golden_items_message_id"), "golden_items", ["message_id"])
    op.create_index(op.f("ix_golden_items_set_id"), "golden_items", ["set_id"])
    with op.batch_alter_table("eval_runs") as batch:
        batch.add_column(sa.Column("golden_set_id", sa.Uuid(), nullable=True))
        batch.add_column(sa.Column("created_by", sa.Uuid(), nullable=True))
        batch.add_column(
            sa.Column("progress", sa.Integer(), server_default=sa.text("0"), nullable=False)
        )
        batch.add_column(sa.Column("report", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("error", sa.Text(), nullable=True))
        batch.add_column(sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
        batch.create_foreign_key(
            op.f("fk_eval_runs_golden_set_id_golden_sets"),
            "golden_sets",
            ["golden_set_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch.create_foreign_key(
            op.f("fk_eval_runs_created_by_users"),
            "users",
            ["created_by"],
            ["id"],
            ondelete="SET NULL",
        )
        batch.create_index(op.f("ix_eval_runs_golden_set_id"), ["golden_set_id"])


def downgrade() -> None:
    """Downgrade schema."""

    with op.batch_alter_table("eval_runs") as batch:
        batch.drop_index(op.f("ix_eval_runs_golden_set_id"))
        batch.drop_constraint(op.f("fk_eval_runs_created_by_users"), type_="foreignkey")
        batch.drop_constraint(op.f("fk_eval_runs_golden_set_id_golden_sets"), type_="foreignkey")
        batch.drop_column("finished_at")
        batch.drop_column("error")
        batch.drop_column("report")
        batch.drop_column("progress")
        batch.drop_column("created_by")
        batch.drop_column("golden_set_id")
    op.drop_index(op.f("ix_golden_items_set_id"), table_name="golden_items")
    op.drop_index(op.f("ix_golden_items_message_id"), table_name="golden_items")
    op.drop_table("golden_items")
    op.drop_index(op.f("ix_golden_sets_workspace_id"), table_name="golden_sets")
    op.drop_table("golden_sets")
