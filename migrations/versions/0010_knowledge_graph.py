"""knowledge graph

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-05 11:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _fk(name: str, column: str, target: str, ondelete: str = "CASCADE") -> sa.ForeignKeyConstraint:
    table, _, ref = target.partition(".")
    return sa.ForeignKeyConstraint(
        [column], [target], name=op.f(f"fk_{name}_{column}_{table}"), ondelete=ondelete
    )


def upgrade() -> None:
    """Upgrade schema."""

    op.add_column(
        "collections",
        sa.Column("graph_config", sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
    )
    op.add_column(
        "collections",
        sa.Column("graph_state", sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
    )
    op.create_table(
        "kg_entities",
        sa.Column("collection_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=300), nullable=False),
        sa.Column("norm", sa.String(length=300), nullable=False),
        sa.Column("type", sa.String(length=40), nullable=False),
        sa.Column("aliases", sa.JSON(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("mention_count", sa.Integer(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        _fk("kg_entities", "collection_id", "collections.id"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_kg_entities")),
        sa.UniqueConstraint(
            "collection_id", "norm", "type", name=op.f("uq_kg_entities_collection_id")
        ),
    )
    op.create_index(op.f("ix_kg_entities_collection_id"), "kg_entities", ["collection_id"])
    op.create_table(
        "kg_mentions",
        sa.Column("entity_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        _fk("kg_mentions", "entity_id", "kg_entities.id"),
        _fk("kg_mentions", "chunk_id", "chunks.id"),
        _fk("kg_mentions", "document_id", "documents.id"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_kg_mentions")),
        sa.UniqueConstraint("entity_id", "chunk_id", name=op.f("uq_kg_mentions_entity_id")),
    )
    for column in ("entity_id", "chunk_id", "document_id"):
        op.create_index(op.f(f"ix_kg_mentions_{column}"), "kg_mentions", [column])
    op.create_table(
        "kg_relations",
        sa.Column("collection_id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("target_id", sa.Uuid(), nullable=False),
        sa.Column("predicate", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        _fk("kg_relations", "collection_id", "collections.id"),
        _fk("kg_relations", "source_id", "kg_entities.id"),
        _fk("kg_relations", "target_id", "kg_entities.id"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_kg_relations")),
        sa.UniqueConstraint(
            "collection_id",
            "source_id",
            "target_id",
            "predicate",
            name=op.f("uq_kg_relations_collection_id"),
        ),
    )
    for column in ("collection_id", "source_id", "target_id"):
        op.create_index(op.f(f"ix_kg_relations_{column}"), "kg_relations", [column])
    op.create_table(
        "kg_evidence",
        sa.Column("relation_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        _fk("kg_evidence", "relation_id", "kg_relations.id"),
        _fk("kg_evidence", "chunk_id", "chunks.id"),
        _fk("kg_evidence", "document_id", "documents.id"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_kg_evidence")),
        sa.UniqueConstraint("relation_id", "chunk_id", name=op.f("uq_kg_evidence_relation_id")),
    )
    for column in ("relation_id", "chunk_id", "document_id"):
        op.create_index(op.f(f"ix_kg_evidence_{column}"), "kg_evidence", [column])
    op.create_table(
        "kg_communities",
        sa.Column("collection_id", sa.Uuid(), nullable=False),
        sa.Column("level", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("entity_ids", sa.JSON(), nullable=False),
        sa.Column("size", sa.Integer(), nullable=False),
        sa.Column("built_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        _fk("kg_communities", "collection_id", "collections.id"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_kg_communities")),
    )
    op.create_index(op.f("ix_kg_communities_collection_id"), "kg_communities", ["collection_id"])


def downgrade() -> None:
    """Downgrade schema."""

    op.drop_index(op.f("ix_kg_communities_collection_id"), table_name="kg_communities")
    op.drop_table("kg_communities")
    for column in ("relation_id", "chunk_id", "document_id"):
        op.drop_index(op.f(f"ix_kg_evidence_{column}"), table_name="kg_evidence")
    op.drop_table("kg_evidence")
    for column in ("collection_id", "source_id", "target_id"):
        op.drop_index(op.f(f"ix_kg_relations_{column}"), table_name="kg_relations")
    op.drop_table("kg_relations")
    for column in ("entity_id", "chunk_id", "document_id"):
        op.drop_index(op.f(f"ix_kg_mentions_{column}"), table_name="kg_mentions")
    op.drop_table("kg_mentions")
    op.drop_index(op.f("ix_kg_entities_collection_id"), table_name="kg_entities")
    op.drop_table("kg_entities")
    op.drop_column("collections", "graph_state")
    op.drop_column("collections", "graph_config")
