"""Context blocks for things that are not retrieved passages: table results, document reads, web
results. They carry the same fields as a passage block so the answer's citations work the same
way: a label to cite, a title, and (where one exists) a document and character span. What kind of
source a block is, and where it came from, is recorded in `notes` (`sql:`, `read:`, `web:`)."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

from app.agents.tools import markdown_table
from app.db.models import Document
from app.ingest.chunking.base import estimate_tokens
from app.retrieve.types import ContextBlock, Passage

NO_COLLECTION = uuid.UUID(int=0)


def relabel(block: ContextBlock, label: str) -> ContextBlock:
    return dataclasses.replace(block, label=label)


def identity(block: ContextBlock) -> tuple:
    """What makes two blocks the same source, so one is never added twice."""
    if block.chunk_ids:
        return ("passage", frozenset(block.chunk_ids))
    return (block.kind, block.document_id, block.char_start, block.char_end, block.text[:80])


def sql_block(label: str, data: dict[str, Any]) -> ContextBlock:
    doc: Document = data["documents"][0]
    table = markdown_table(data["columns"], [tuple(r) for r in data["rows"]])
    text = f"Query: {data['sql']}\n\n{table}"
    return ContextBlock(
        label=label,
        text=text,
        document_id=doc.id,
        collection_id=doc.collection_id,
        title=f"Table: {doc.title}",
        page=None,
        heading_path=[],
        char_start=0,
        char_end=0,
        chunk_ids=[],
        retrieved_chunk_ids=[],
        score=1.0,
        tokens=estimate_tokens(text),
        notes=[f"sql:{data['sql'][:200]}"],
    )


def read_block(label: str, data: dict[str, Any]) -> ContextBlock:
    doc: Document = data["document"]
    text = data["text"]
    return ContextBlock(
        label=label,
        text=text,
        document_id=doc.id,
        collection_id=doc.collection_id,
        title=doc.title,
        page=data.get("page"),
        heading_path=[],
        char_start=data["char_start"],
        char_end=data["char_end"],
        chunk_ids=[],
        retrieved_chunk_ids=[],
        score=1.0,
        tokens=estimate_tokens(text),
        notes=[f"read:{doc.id}"],
        passages=[Passage(doc.id, data["char_start"], data["char_end"])],
    )


def web_block(label: str, result: dict[str, Any]) -> ContextBlock:
    url = str(result.get("url", ""))
    text = " ".join(str(result.get("content", "")).split())[:1500] or str(result.get("title", ""))
    return ContextBlock(
        label=label,
        text=text,
        document_id=uuid.uuid5(uuid.NAMESPACE_URL, url or text),
        collection_id=NO_COLLECTION,
        title=str(result.get("title") or url or "Web result")[:200],
        page=None,
        heading_path=[],
        char_start=0,
        char_end=0,
        chunk_ids=[],
        retrieved_chunk_ids=[],
        score=0.5,
        tokens=estimate_tokens(text),
        notes=[f"web:{url}"],
    )
