"""Writing a document's extracted graph to the database (Phase 5.6).

A document's contribution is replaced as a whole on every (re-)extraction: its old mentions and
evidence go first, then the new ones are added, entities are resolved against what the collection
already knows, and anything left with no evidence at all (an entity no chunk mentions, a relation no
chunk states) is removed. So re-ingesting a document, or deleting it, never leaves ghosts, and
every edge in the graph links back to text that is actually still there.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from sqlalchemy import delete, exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, KgEntity, KgEvidence, KgMention, KgRelation
from app.graph.extract import Extraction
from app.graph.resolve import EntityIndex, Known, compatible, normalize

MAX_ALIASES = 12
MAX_DESCRIPTION = 400


@dataclass
class Applied:
    touched_entities: set[uuid.UUID] = field(default_factory=set)
    touched_relations: set[uuid.UUID] = field(default_factory=set)
    removed_entities: list[uuid.UUID] = field(default_factory=list)
    removed_relations: list[uuid.UUID] = field(default_factory=list)
    mentions: int = 0
    evidence: int = 0
    created_entities: int = 0
    merged: int = 0


async def clear_document(session: AsyncSession, document_id: uuid.UUID) -> None:
    await session.execute(delete(KgMention).where(KgMention.document_id == document_id))
    await session.execute(delete(KgEvidence).where(KgEvidence.document_id == document_id))


async def prune(
    session: AsyncSession, collection_id: uuid.UUID
) -> tuple[list[uuid.UUID], list[uuid.UUID]]:
    """Delete relations without evidence and entities without mentions. Returns what was removed
    as (entity ids, relation ids) so the vector index can follow."""
    relations = list(
        (
            await session.execute(
                select(KgRelation.id).where(
                    KgRelation.collection_id == collection_id,
                    ~exists().where(KgEvidence.relation_id == KgRelation.id),
                )
            )
        ).scalars()
    )
    if relations:
        await session.execute(delete(KgRelation).where(KgRelation.id.in_(relations)))
    entities = list(
        (
            await session.execute(
                select(KgEntity.id).where(
                    KgEntity.collection_id == collection_id,
                    ~exists().where(KgMention.entity_id == KgEntity.id),
                )
            )
        ).scalars()
    )
    if entities:
        # relations that pointed at them go with them (foreign keys cascade)
        gone = list(
            (
                await session.execute(
                    select(KgRelation.id).where(
                        (KgRelation.source_id.in_(entities)) | (KgRelation.target_id.in_(entities))
                    )
                )
            ).scalars()
        )
        relations += gone
        await session.execute(delete(KgEntity).where(KgEntity.id.in_(entities)))
    return entities, relations


async def refresh_counts(session: AsyncSession, collection_id: uuid.UUID) -> None:
    """Mention counts and relation weights, recomputed from the evidence."""
    counts = dict(
        (
            await session.execute(
                select(KgMention.entity_id, func.count())
                .join(KgEntity, KgEntity.id == KgMention.entity_id)
                .where(KgEntity.collection_id == collection_id)
                .group_by(KgMention.entity_id)
            )
        ).all()
    )
    for entity in (
        await session.execute(select(KgEntity).where(KgEntity.collection_id == collection_id))
    ).scalars():
        entity.mention_count = counts.get(entity.id, 0)
    weights = dict(
        (
            await session.execute(
                select(KgEvidence.relation_id, func.count())
                .join(KgRelation, KgRelation.id == KgEvidence.relation_id)
                .where(KgRelation.collection_id == collection_id)
                .group_by(KgEvidence.relation_id)
            )
        ).all()
    )
    for relation in (
        await session.execute(select(KgRelation).where(KgRelation.collection_id == collection_id))
    ).scalars():
        relation.weight = float(weights.get(relation.id, 0))


async def forget_document(
    session: AsyncSession, collection_id: uuid.UUID, document_id: uuid.UUID
) -> Applied:
    """Remove what only `document_id` contributed to the graph: its mentions and evidence, then
    the entities and relations nothing else supports. Counts are recomputed for what remains."""
    result = Applied()
    await clear_document(session, document_id)
    await session.flush()
    result.removed_entities, result.removed_relations = await prune(session, collection_id)
    await refresh_counts(session, collection_id)
    return result


async def apply_extractions(
    session: AsyncSession,
    collection_id: uuid.UUID,
    document: Document,
    items: list[tuple[uuid.UUID, Extraction]],
) -> Applied:
    """Replace `document`'s part of the graph with `items` (chunk id, what was extracted)."""
    result = Applied()
    await clear_document(session, document.id)
    await prune(session, collection_id)  # entities only this document mentioned are gone now
    existing = list(
        (
            await session.execute(select(KgEntity).where(KgEntity.collection_id == collection_id))
        ).scalars()
    )
    entities: dict[uuid.UUID, KgEntity] = {e.id: e for e in existing}
    index = EntityIndex(
        Known(e.id, e.name, e.norm, e.type, list(e.aliases or [])) for e in existing
    )
    relations = {
        (r.source_id, r.target_id, r.predicate): r
        for r in (
            await session.execute(
                select(KgRelation).where(KgRelation.collection_id == collection_id)
            )
        ).scalars()
    }
    mentioned: set[tuple[uuid.UUID, uuid.UUID]] = set()
    evidenced: set[tuple[uuid.UUID, uuid.UUID]] = set()
    # There are no ORM relationships between these tables, so SQLAlchemy does not know to write
    # entities before the mentions that point at them: flush in dependency order ourselves.
    new_mentions: list[KgMention] = []
    new_evidence: list[KgEvidence] = []
    new_relations: list[KgRelation] = []

    def resolve(name: str, kind: str, description: str) -> KgEntity:
        known = index.match(name, kind)
        if known is not None:
            entity = entities[known.id]
            result.merged += 1 if normalize(name) != entity.norm else 0
            surface = {entity.name, *(entity.aliases or [])}
            if name not in surface and len(entity.aliases or []) < MAX_ALIASES:
                entity.aliases = [*(entity.aliases or []), name]
                known.aliases = list(entity.aliases)
            if (
                entity.type in ("OTHER", "CONCEPT")
                and kind not in ("OTHER", "CONCEPT")
                and compatible(entity.type, kind)
            ):
                entity.type, known.type = kind, kind
            if len(description) > len(entity.description or ""):
                entity.description = description[:MAX_DESCRIPTION]
            return entity
        entity = KgEntity(
            id=uuid.uuid4(),
            collection_id=collection_id,
            name=name,
            norm=normalize(name) or name.casefold(),
            type=kind,
            aliases=[],
            description=description[:MAX_DESCRIPTION],
            mention_count=0,
        )
        session.add(entity)
        entities[entity.id] = entity
        index.add(Known(entity.id, entity.name, entity.norm, entity.type, []))
        result.created_entities += 1
        return entity

    for chunk_id, extraction in items:
        local: dict[str, KgEntity] = {}
        for e in extraction.entities:
            entity = resolve(e.name, e.type, e.description)
            local[e.name] = entity
            if (entity.id, chunk_id) not in mentioned:
                mentioned.add((entity.id, chunk_id))
                new_mentions.append(
                    KgMention(
                        id=uuid.uuid4(),
                        entity_id=entity.id,
                        chunk_id=chunk_id,
                        document_id=document.id,
                    )
                )
                result.mentions += 1
            result.touched_entities.add(entity.id)
        for r in extraction.relations:
            source, target = local.get(r.source), local.get(r.target)
            if source is None or target is None or source.id == target.id:
                continue
            key = (source.id, target.id, r.predicate)
            relation = relations.get(key)
            if relation is None:
                relation = KgRelation(
                    id=uuid.uuid4(),
                    collection_id=collection_id,
                    source_id=source.id,
                    target_id=target.id,
                    predicate=r.predicate,
                    description=r.description,
                    weight=0.0,
                )
                new_relations.append(relation)
                relations[key] = relation
            elif len(r.description) > len(relation.description or ""):
                relation.description = r.description
            if (relation.id, chunk_id) not in evidenced:
                evidenced.add((relation.id, chunk_id))
                new_evidence.append(
                    KgEvidence(
                        id=uuid.uuid4(),
                        relation_id=relation.id,
                        chunk_id=chunk_id,
                        document_id=document.id,
                    )
                )
                result.evidence += 1
            result.touched_relations.add(relation.id)
    await session.flush()  # entities first
    session.add_all([*new_relations, *new_mentions])
    await session.flush()
    session.add_all(new_evidence)
    await session.flush()
    await refresh_counts(session, collection_id)
    result.removed_entities, result.removed_relations = await prune(session, collection_id)
    result.touched_entities -= set(result.removed_entities)
    result.touched_relations -= set(result.removed_relations)
    await session.flush()
    return result


async def stats(session: AsyncSession, collection_id: uuid.UUID) -> dict[str, int]:
    async def count(model, *where) -> int:
        return (
            await session.execute(select(func.count()).select_from(model).where(*where))
        ).scalar_one()

    from app.db.models import KgCommunity

    return {
        "entities": await count(KgEntity, KgEntity.collection_id == collection_id),
        "relations": await count(KgRelation, KgRelation.collection_id == collection_id),
        "communities": await count(KgCommunity, KgCommunity.collection_id == collection_id),
    }
