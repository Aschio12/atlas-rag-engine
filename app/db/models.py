"""ORM models. Portable types (Uuid, JSON, String enums) so tests can run on SQLite."""

import enum
import uuid
from datetime import UTC, date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, IdMixin, TimestampMixin


def _enum(e: type[enum.Enum]) -> Enum:
    # Stored as VARCHAR + CHECK, so adding a member never needs an ALTER TYPE.
    return Enum(e, native_enum=False, length=32, values_callable=lambda x: [m.value for m in x])


class Role(enum.StrEnum):
    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


class User(IdMixin, TimestampMixin, Base):
    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    display_name: Mapped[str] = mapped_column(String(120), default="")
    is_active: Mapped[bool] = mapped_column(default=True)


class Workspace(IdMixin, TimestampMixin, Base):
    __tablename__ = "workspaces"

    name: Mapped[str] = mapped_column(String(120))
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    plan: Mapped[str] = mapped_column(String(32), default="free")
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    # Content rules for answers (Phase 4.6): a validated WorkspacePolicy as JSON.
    policy: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))

    members: Mapped[list["WorkspaceMember"]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan", passive_deletes=True
    )
    collections: Mapped[list["Collection"]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan", passive_deletes=True
    )
    retrievals: Mapped[list["Retrieval"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    memory_facts: Mapped[list["MemoryFact"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    agent_runs: Mapped[list["AgentRun"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    agent_teams: Mapped[list["AgentTeam"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    agents: Mapped[list["Agent"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    automations: Mapped[list["Automation"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    usage_counters: Mapped[list["UsageCounter"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    api_keys: Mapped[list["ApiKey"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    widget_sites: Mapped[list["WidgetSite"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )


class WorkspaceMember(IdMixin, TimestampMixin, Base):
    __tablename__ = "workspace_members"
    __table_args__ = (UniqueConstraint("workspace_id", "user_id"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[Role] = mapped_column(_enum(Role), default=Role.MEMBER)

    workspace: Mapped[Workspace] = relationship(back_populates="members")


class ChunkingStrategy(enum.StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    PARENT_CHILD = "parent_child"
    CONTEXTUAL = "contextual"


class DocumentStatus(enum.StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class SourceType(enum.StrEnum):
    WEB = "web"
    GITHUB = "github"


class SourceStatus(enum.StrEnum):
    IDLE = "idle"  # created or finished with nothing running
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Collection(IdMixin, TimestampMixin, Base):
    __tablename__ = "collections"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="")
    chunking_strategy: Mapped[ChunkingStrategy] = mapped_column(
        _enum(ChunkingStrategy), default=ChunkingStrategy.RECURSIVE
    )
    embed_model: Mapped[str] = mapped_column(String(200), default="BAAI/bge-small-en-v1.5")
    # Validated ChunkingConfig as JSON; fixed at creation, like the strategy (changing either
    # means re-indexing, Phase 2.8). Missing keys fall back to the ChunkingConfig defaults.
    chunking_config: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))
    # Validated EnrichmentConfig as JSON (Phase 2.5); missing keys fall back to its defaults.
    enrichment_config: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))
    # Knowledge graph settings (Phase 5.6): a validated GraphConfig as JSON; {} means no graph.
    graph_config: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))
    # What the last graph build produced: status, counts, whether communities are stale.
    graph_state: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))

    workspace: Mapped[Workspace] = relationship(back_populates="collections")
    documents: Mapped[list["Document"]] = relationship(
        back_populates="collection", cascade="all, delete-orphan", passive_deletes=True
    )
    sources: Mapped[list["Source"]] = relationship(
        back_populates="collection", cascade="all, delete-orphan", passive_deletes=True
    )


class Source(IdMixin, TimestampMixin, Base):
    """An external place documents are pulled from (a website, a GitHub repository). A sync
    discovers its items and adds or updates the matching documents (Phase 2.7)."""

    __tablename__ = "sources"
    __table_args__ = (UniqueConstraint("collection_id", "name"),)

    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    type: Mapped[SourceType] = mapped_column(_enum(SourceType))
    name: Mapped[str] = mapped_column(String(200))
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[SourceStatus] = mapped_column(_enum(SourceStatus), default=SourceStatus.IDLE)
    # discovered / created / updated / unchanged / failed counts and the first few errors
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    collection: Mapped[Collection] = relationship(back_populates="sources")


class Document(IdMixin, TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("collection_id", "content_hash"),)

    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(500))
    source_type: Mapped[str] = mapped_column(String(32))  # file | url | text | github
    source_uri: Mapped[str | None] = mapped_column(String(2000))
    content_hash: Mapped[str] = mapped_column(String(64))  # sha256, dedup per collection
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[DocumentStatus] = mapped_column(
        _enum(DocumentStatus), default=DocumentStatus.PENDING
    )
    meta: Mapped[dict] = mapped_column("metadata", JSON, default=dict)
    # User-defined attributes (year, author, tags, ...), searchable as filters (Phase 3.7).
    attributes: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))
    # The source that produced this document, if any (kept when the source is deleted).
    source_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("sources.id", ondelete="SET NULL"), index=True
    )

    collection: Mapped[Collection] = relationship(back_populates="documents")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(IdMixin, Base):
    """A retrievable passage. Its id is also the point id in the vector store."""

    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_id", "ordinal"),)

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="SET NULL"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    # Character offsets into the parsed document text, used for citation highlighting.
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    page: Mapped[int | None] = mapped_column(Integer)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    meta: Mapped[dict] = mapped_column("metadata", JSON, default=dict)

    document: Mapped[Document] = relationship(back_populates="chunks")


class Retrieval(IdMixin, Base):
    """A saved search: the question, how it went, and the whole trace for the Inspector
    (Phase 3.8). Passage text is not kept, only what identifies and explains each hit; the
    chunks themselves are fetched from their own tables."""

    __tablename__ = "retrievals"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True
    )
    query: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(16))
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    took_ms: Mapped[float] = mapped_column(Float, default=0.0)
    record: Mapped[dict] = mapped_column(JSON, default=dict)  # hits, context, warnings, trace
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )


class JobState(enum.StrEnum):
    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    ENRICHING = "enriching"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    DONE = "done"
    FAILED = "failed"


class IngestJob(IdMixin, TimestampMixin, Base):
    __tablename__ = "ingest_jobs"

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    state: Mapped[JobState] = mapped_column(_enum(JobState), default=JobState.QUEUED, index=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)  # 0-100
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    # Per-run switches, e.g. {"reparse": false} to rebuild chunks and vectors from stored text.
    options: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Queue bookkeeping: a queued job is not picked up before `run_after` (retry backoff), and a
    # running job whose `locked_until` lease has expired is presumed orphaned by a dead worker.
    run_after: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MessageRole(enum.StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class Conversation(IdMixin, TimestampMixin, Base):
    __tablename__ = "conversations"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200), default="New conversation")
    # Rolling summary of the oldest messages (Phase 4.4): `summarized_count` messages, counted from
    # the start of the conversation, are folded into `summary`; newer ones are sent verbatim.
    summary: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    summarized_count: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Message.created_at",
    )


class Message(IdMixin, TimestampMixin, Base):
    __tablename__ = "messages"

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[MessageRole] = mapped_column(_enum(MessageRole))
    content: Mapped[str] = mapped_column(Text)
    citations: Mapped[list] = mapped_column(JSON, default=list)
    # Per-stage scores and reasons, rendered by the Retrieval Inspector (Phase 3.8).
    retrieval_trace: Mapped[dict | None] = mapped_column(JSON)
    # Tokens, latency per stage and cost (Phase 6.8).
    usage: Mapped[dict | None] = mapped_column(JSON)
    feedback: Mapped[int | None] = mapped_column(Integer)  # -1, 0, +1
    # Everything else worth knowing about an answer (Phase 4): confidence, grounding, guardrail
    # findings, the prompt version, warnings, whether it abstained.
    meta: Mapped[dict | None] = mapped_column("metadata", JSON)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class MemoryFact(IdMixin, TimestampMixin, Base):
    """A long-term fact the assistant is told in every conversation of a workspace (Phase 4.4):
    "answer in British English", "our fiscal year starts in April". Written by people, so they
    can read, correct and switch off what the assistant 'remembers'."""

    __tablename__ = "memory_facts"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    text: Mapped[str] = mapped_column(String(500))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )


class KgEntity(IdMixin, Base):
    """A thing the documents talk about (a person, product, place, concept), with aliases merged
    into one node (Phase 5.6)."""

    __tablename__ = "kg_entities"
    __table_args__ = (UniqueConstraint("collection_id", "norm", "type"),)

    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(300))  # the canonical form shown to people
    norm: Mapped[str] = mapped_column(String(300))  # the normalised form used for matching
    type: Mapped[str] = mapped_column(String(40), default="OTHER")
    aliases: Mapped[list] = mapped_column(JSON, default=list)
    description: Mapped[str] = mapped_column(Text, default="")
    mention_count: Mapped[int] = mapped_column(Integer, default=0)


class KgMention(IdMixin, Base):
    """An entity occurs in a chunk: the link back to the source text."""

    __tablename__ = "kg_mentions"
    __table_args__ = (UniqueConstraint("entity_id", "chunk_id"),)

    entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("kg_entities.id", ondelete="CASCADE"), index=True
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )


class KgRelation(IdMixin, Base):
    """A directed, labelled edge between two entities. Its weight is how many chunks say it."""

    __tablename__ = "kg_relations"
    __table_args__ = (UniqueConstraint("collection_id", "source_id", "target_id", "predicate"),)

    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("kg_entities.id", ondelete="CASCADE"), index=True
    )
    target_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("kg_entities.id", ondelete="CASCADE"), index=True
    )
    predicate: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="")
    weight: Mapped[float] = mapped_column(Float, default=1.0)


class KgEvidence(IdMixin, Base):
    """A chunk that states a relation: every edge links back to the text that supports it."""

    __tablename__ = "kg_evidence"
    __table_args__ = (UniqueConstraint("relation_id", "chunk_id"),)

    relation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("kg_relations.id", ondelete="CASCADE"), index=True
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )


class KgCommunity(IdMixin, Base):
    """A cluster of closely connected entities with a written summary (for global questions)."""

    __tablename__ = "kg_communities"

    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    level: Mapped[int] = mapped_column(Integer, default=0)  # 0 = finest
    title: Mapped[str] = mapped_column(String(200))
    summary: Mapped[str] = mapped_column(Text)
    entity_ids: Mapped[list] = mapped_column(JSON, default=list)
    size: Mapped[int] = mapped_column(Integer, default=0)
    built_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class AgentRun(IdMixin, Base):
    """One run of an agent, a research job or a team (Phase 5): what was asked, how it went and the
    answer. The steps it took are in `AgentStep`. Statuses are plain strings so adding one never
    needs a database migration."""

    __tablename__ = "agent_runs"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True
    )
    kind: Mapped[str] = mapped_column(String(16))  # agent | research | team
    question: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)  # 0-100
    route: Mapped[str | None] = mapped_column(String(32))
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    usage: Mapped[dict] = mapped_column(JSON, default=dict)  # calls, tokens, latency
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    steps: Mapped[list["AgentStep"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True, order_by="AgentStep.seq"
    )


class AgentStep(IdMixin, Base):
    """One step of a run, for the UI timeline: a short summary (never raw model reasoning), the tool
    used, how big its result was, how long it took and what it cost."""

    __tablename__ = "agent_steps"
    __table_args__ = (UniqueConstraint("run_id", "seq"),)

    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True
    )
    seq: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(32))  # route, plan, search, grade, rewrite, tool, ...
    summary: Mapped[str] = mapped_column(Text)
    tool: Mapped[str | None] = mapped_column(String(64))
    input: Mapped[dict] = mapped_column(JSON, default=dict)
    result_size: Mapped[int] = mapped_column(Integer, default=0)  # characters or items returned
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    tokens: Mapped[dict] = mapped_column(JSON, default=dict)
    data: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class AgentTeam(IdMixin, TimestampMixin, Base):
    """A configurable team of agent roles (Researcher, Critic, Writer, ...) written in YAML."""

    __tablename__ = "agent_teams"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    config: Mapped[str] = mapped_column(Text)  # the YAML as written, so comments survive edits
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )


class EvalStatus(enum.StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class EvalRun(IdMixin, TimestampMixin, Base):
    __tablename__ = "eval_runs"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    suite: Mapped[str] = mapped_column(String(120), index=True)
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[EvalStatus] = mapped_column(_enum(EvalStatus), default=EvalStatus.RUNNING)
    # Phase 6: which golden set, who started it, how far it is, the full per-question report.
    golden_set_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("golden_sets.id", ondelete="SET NULL"), index=True
    )
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    progress: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    report: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class GoldenSet(IdMixin, TimestampMixin, Base):
    """A named list of questions with known answers, kept per workspace (Phase 6.1)."""

    __tablename__ = "golden_sets"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))


class GoldenItem(IdMixin, TimestampMixin, Base):
    """One question: the evidence that answers it (or none, if it is unanswerable), a reference
    answer, where it came from and whether a person has checked it."""

    __tablename__ = "golden_items"
    __table_args__ = (UniqueConstraint("set_id", "ref"),)

    set_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("golden_sets.id", ondelete="CASCADE"), index=True
    )
    ref: Mapped[str] = mapped_column(String(64))  # the question's id inside its set ("k01")
    question: Mapped[str] = mapped_column(Text)
    evidence: Mapped[list] = mapped_column(JSON, default=list)  # [{document, contains}]
    answerable: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    reference: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    tag: Mapped[str] = mapped_column(String(40), default="", server_default=text("''"))
    source: Mapped[str] = mapped_column(String(16), default="hand", server_default=text("'hand'"))
    reviewed: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    smoke: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # The thumbs-down answer this question was promoted from (Phase 6.9).
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL"), index=True
    )


class Agent(IdMixin, TimestampMixin, Base):
    """A saved assistant (Phase 9.1): a name, who it should be, and how it answers."""

    __tablename__ = "agents"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    persona: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    # A validated AgentConfig as JSON: collections, tools, model, strategy, retrieval settings.
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    template: Mapped[str | None] = mapped_column(String(40))  # the template it was cloned from
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )


class Automation(IdMixin, TimestampMixin, Base):
    """When something happens (a schedule, a new document, a webhook call), do something (run an
    agent, post its answer, refresh a connector) (Phase 9.4)."""

    __tablename__ = "automations"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    trigger_type: Mapped[str] = mapped_column(String(16), index=True)
    trigger: Mapped[dict] = mapped_column(JSON, default=dict)
    action_type: Mapped[str] = mapped_column(String(24))
    action: Mapped[dict] = mapped_column(JSON, default=dict)  # may hold a secret webhook URL
    token_hash: Mapped[str | None] = mapped_column(String(64))  # webhook trigger: SHA-256 only
    next_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_status: Mapped[str | None] = mapped_column(String(16))
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )

    runs: Mapped[list["AutomationRun"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )


class AutomationRun(IdMixin, Base):
    """One firing of an automation. This table is also the queue: a run waits as `queued`."""

    __tablename__ = "automation_runs"

    automation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("automations.id", ondelete="CASCADE"), index=True
    )
    trigger: Mapped[str] = mapped_column(String(16))  # schedule | new_document | webhook | manual
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)  # e.g. which documents arrived
    result: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    run_after: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class UsageCounter(IdMixin, Base):
    """How many requests of a kind a workspace made on a day (Phase 10.2)."""

    __tablename__ = "usage_counters"
    __table_args__ = (UniqueConstraint("workspace_id", "day", "kind"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    day: Mapped[date] = mapped_column(Date)
    kind: Mapped[str] = mapped_column(String(16))
    count: Mapped[int] = mapped_column(Integer, default=0)


class ApiKey(IdMixin, TimestampMixin, Base):
    """A workspace key for programs (the MCP server, Phase 10.7). Only its hash is stored."""

    __tablename__ = "api_keys"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    prefix: Mapped[str] = mapped_column(String(20))  # enough to recognise it by
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )


class WidgetSite(IdMixin, TimestampMixin, Base):
    """A website allowed to embed the chat (Phase 10.6). Its key is public by nature."""

    __tablename__ = "widget_sites"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    key: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    allowed_origins: Mapped[list] = mapped_column(JSON, default=list)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
