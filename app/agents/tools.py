"""Tools an agent can use (Phase 5.5): a small registry with schemas and permissions.

Each tool has a name, a description and a typed argument model whose JSON schema is shown to the
model. A tool call never raises into the agent: bad arguments, a forbidden tool, a timeout or a
provider outage come back as a failed `ToolResult` with a short message the agent can react to.

* `search_collection`: hybrid search over the collections the agent may use.
* `read_document`: read a stretch of a document's stored text (by id or title, optionally one page).
* `sql_query`: read-only SQL over the workspace's CSV documents, loaded into a throwaway in-memory
  SQLite database. The sandbox allows a single SELECT, nothing else (an authoriser rejects every
  other action: no writes, no ATTACH, no PRAGMA), caps rows and runtime, and is rebuilt per call.
* `calculator`: arithmetic by walking a parsed expression, never by `eval`.
* `web_search`: only when a SearXNG-compatible endpoint is configured; its results are untrusted
  text like any retrieved passage.

Which tools an agent may call is part of its configuration, and a workspace policy can narrow it.
"""

from __future__ import annotations

import ast
import asyncio
import csv
import io
import json
import math
import operator
import re
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import Collection, Document, DocumentStatus
from app.ingest import keys
from app.ingest.files import decode_text
from app.ingest.parsers import ParsedDocument
from app.providers.errors import ProviderError
from app.providers.registry import Providers
from app.storage import BlobNotFound, BlobStore

MAX_RESULT_CHARS = 6000  # what one tool call may put in front of the model
TOOL_TIMEOUT_S = 30.0


@dataclass
class ToolContext:
    session: AsyncSession
    providers: Providers
    blobs: BlobStore
    settings: Settings
    workspace_id: uuid.UUID
    collections: list[Collection]  # what the agent may touch
    http: httpx.AsyncClient | None = None  # for web search; tests inject a mock transport


@dataclass
class ToolResult:
    ok: bool
    content: str  # what the model reads (capped)
    data: dict[str, Any] = field(default_factory=dict)  # structured, for the agent's own use


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    handler: Callable[[ToolContext, Any], Awaitable[ToolResult]]
    available: Callable[[Settings], bool] = lambda settings: True

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args.model_json_schema(),
        }


def _clip(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---- calculator -------------------------------------------------------------------------------

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
MAX_EXPRESSION = 200
MAX_EXPONENT = 64
MAX_MAGNITUDE = 1e100


class CalculatorError(ValueError):
    pass


THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")  # 1,234,567 but not round(2.5, 1)


def calculate(expression: str) -> float | int:
    """Evaluate an arithmetic expression: numbers, + - * / // % **, parentheses, a few functions."""
    if len(expression) > MAX_EXPRESSION:
        raise CalculatorError(f"the expression is longer than {MAX_EXPRESSION} characters")
    cleaned = THOUSANDS.sub("", expression).replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(cleaned.strip(), mode="eval")
    except SyntaxError:
        raise CalculatorError("not a valid arithmetic expression") from None

    def walk(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            if isinstance(node.value, bool):
                raise CalculatorError("booleans are not numbers")
            return node.value
        if isinstance(node, ast.Name) and node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXPONENT or abs(left) > 1e6):
                raise CalculatorError("that power is too large")
            if isinstance(node.op, ast.Div | ast.FloorDiv | ast.Mod) and right == 0:
                raise CalculatorError("division by zero")
            return _BINARY[type(node.op)](left, right)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and not node.keywords
        ):
            return _FUNCTIONS[node.func.id](*(walk(a) for a in node.args))
        raise CalculatorError("only arithmetic is supported")

    try:
        result = walk(tree)
    except (ArithmeticError, ValueError, TypeError) as exc:
        if isinstance(exc, CalculatorError):
            raise
        raise CalculatorError(f"cannot compute that ({type(exc).__name__})") from None
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise CalculatorError("the result is not a finite number")
    if abs(result) > MAX_MAGNITUDE:
        raise CalculatorError("the result is too large")
    return result


class CalculatorArgs(BaseModel):
    expression: str = Field(description="Arithmetic such as '(1200 * 0.15) / 4' or 'sqrt(144)'")


async def _calculator(ctx: ToolContext, args: CalculatorArgs) -> ToolResult:
    try:
        value = calculate(args.expression)
    except CalculatorError as exc:
        return ToolResult(False, f"calculator: {exc}")
    shown = f"{value:.10g}" if isinstance(value, float) else str(value)
    return ToolResult(True, f"{args.expression.strip()} = {shown}", {"value": value})


# ---- sql over CSV documents -------------------------------------------------------------------

MAX_TABLES = 10
MAX_TABLE_BYTES = 5 * 1024 * 1024
MAX_TABLE_ROWS = 50_000
MAX_COLUMNS = 60
MAX_RESULT_ROWS = 100
SQL_TIMEOUT_S = 2.0
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


class SqlError(ValueError):
    pass


def identifier(raw: str, taken: set[str], fallback: str = "col") -> str:
    name = re.sub(r"[^0-9a-z]+", "_", raw.strip().casefold()).strip("_") or fallback
    if name[0].isdigit():
        name = f"{fallback}_{name}"
    base, n = name, 2
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    taken.add(name)
    return name


def _typed(values: list[str]) -> tuple[str, list[Any]]:
    cells = [v.strip() for v in values]
    present = [v for v in cells if v != ""]
    for kind, convert in (("INTEGER", int), ("REAL", float)):
        try:
            for v in present:
                convert(v.replace(",", "") if kind == "REAL" else v)
        except ValueError:
            continue
        return kind, [
            None if v == "" else convert(v.replace(",", "") if kind == "REAL" else v) for v in cells
        ]
    return "TEXT", [None if v == "" else v for v in cells]


def parse_table(data: bytes) -> tuple[list[str], list[str], list[tuple]]:
    """A CSV file as (column names, column SQL types, rows), with types guessed per column."""
    text, _ = decode_text(data)
    first = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = max(",;\t|", key=lambda d: (first.count(d), d == ","))  # the header decides
    rows = [
        r for r in csv.reader(io.StringIO(text), delimiter=delimiter) if any(c.strip() for c in r)
    ]
    if len(rows) < 2:
        raise SqlError("the table has no data rows")
    header, body = rows[0][:MAX_COLUMNS], rows[1 : MAX_TABLE_ROWS + 1]
    taken: set[str] = set()
    names = [identifier(h, taken) for h in header]
    columns = [[(r[i] if i < len(r) else "") for r in body] for i in range(len(names))]
    typed = [_typed(col) for col in columns]
    return names, [t for t, _ in typed], list(zip(*(v for _, v in typed), strict=True))


def build_database(
    tables: dict[str, tuple[list[str], list[str], list[tuple]]],
) -> sqlite3.Connection:
    """An in-memory database holding `tables`, locked down to reading."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    for name, (columns, types, rows) in tables.items():
        defs = ", ".join(f'"{c}" {t}' for c, t in zip(columns, types, strict=True))
        conn.execute(f'CREATE TABLE "{name}" ({defs})')
        marks = ", ".join("?" for _ in columns)
        conn.executemany(f'INSERT INTO "{name}" VALUES ({marks})', rows)
    conn.commit()

    def authorise(action, *_args):
        return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY

    conn.set_authorizer(authorise)
    return conn


def run_select(
    conn: sqlite3.Connection,
    sql: str,
    *,
    limit: int = MAX_RESULT_ROWS,
    timeout_s: float = SQL_TIMEOUT_S,
) -> tuple[list[str], list[tuple], bool]:
    """Run one SELECT. Returns (columns, rows, truncated). Anything else is a SqlError."""
    statement = sql.strip().rstrip(";").strip()
    if not statement:
        raise SqlError("the query is empty")
    if not re.match(r"(?is)^(select|with)\b", statement):
        raise SqlError("only SELECT queries are allowed")
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cursor = conn.execute(statement)
        rows = cursor.fetchmany(limit + 1)
        columns = [d[0] for d in cursor.description or []]
    except sqlite3.OperationalError as exc:
        message = "the query took too long" if "interrupted" in str(exc) else str(exc)
        raise SqlError(message) from None
    except (sqlite3.DatabaseError, sqlite3.ProgrammingError) as exc:
        raise SqlError(str(exc)) from None
    finally:
        conn.set_progress_handler(None, 0)
    return columns, rows[:limit], len(rows) > limit


def markdown_table(columns: list[str], rows: list[tuple]) -> str:
    def cell(v: Any) -> str:
        return "" if v is None else str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


class SqlArgs(BaseModel):
    sql: str | None = Field(None, description="One read-only SELECT over the tables")
    describe: bool = Field(False, description="List the tables, their columns and a few rows")


async def load_tables(ctx: ToolContext) -> tuple[dict[str, tuple], dict[str, Document]]:
    """The workspace's CSV documents as tables: name -> (columns, types, rows), name -> document."""
    ids = [c.id for c in ctx.collections]
    rows = (
        (
            await ctx.session.execute(
                select(Document)
                .where(Document.collection_id.in_(ids), Document.status == DocumentStatus.READY)
                .order_by(Document.title, Document.id)
            )
        )
        .scalars()
        .all()
        if ids
        else []
    )
    by_collection = {c.id: c for c in ctx.collections}
    tables: dict[str, tuple] = {}
    documents: dict[str, Document] = {}
    taken: set[str] = set()
    for doc in rows:
        if (doc.meta or {}).get("kind") != "csv" or doc.size_bytes > MAX_TABLE_BYTES:
            continue
        if len(tables) >= MAX_TABLES:
            break
        collection = by_collection[doc.collection_id]
        try:
            data = await ctx.blobs.get(
                keys.original_key(collection.workspace_id, collection.id, doc.id)
            )
            parsed = parse_table(data)
        except (BlobNotFound, SqlError):
            continue
        name = identifier(doc.title, taken, "table")
        tables[name], documents[name] = parsed, doc
    return tables, documents


async def _sql_query(ctx: ToolContext, args: SqlArgs) -> ToolResult:
    tables, documents = await load_tables(ctx)
    if not tables:
        return ToolResult(False, "sql_query: there are no CSV documents to query")
    if args.describe or not args.sql:
        lines = []
        for name, (columns, types, rows) in tables.items():
            cols = ", ".join(f"{c} {t}" for c, t in zip(columns, types, strict=True))
            lines.append(f"table {name} ({len(rows)} rows): {cols}")
        return ToolResult(True, "\n".join(lines), {"tables": list(tables)})
    conn = build_database(tables)
    try:
        columns, rows, truncated = await asyncio.to_thread(run_select, conn, args.sql)
    except SqlError as exc:
        return ToolResult(False, f"sql_query: {exc}")
    finally:
        conn.close()
    used = [n for n in tables if re.search(rf'(?i)\b"?{re.escape(n)}"?\b', args.sql)]
    text = markdown_table(columns, rows) + (f"\n(first {len(rows)} rows)" if truncated else "")
    return ToolResult(
        True,
        text if rows else "(no rows)",
        {
            "columns": columns,
            "rows": [list(r) for r in rows],
            "sql": args.sql.strip(),
            "documents": [documents[n] for n in used],
            "tables": used,
        },
    )


# ---- reading documents ------------------------------------------------------------------------

MAX_READ_CHARS = 20_000


class ReadArgs(BaseModel):
    document: str = Field(description="A document's id or exact title")
    start: int = Field(
        0, ge=0, description="Character offset to start from (within the page, if given)"
    )
    length: int = Field(4000, ge=1, le=MAX_READ_CHARS)
    page: int | None = Field(None, ge=1, description="Read from the start of this page")


async def find_document(ctx: ToolContext, reference: str) -> Document:
    ids = [c.id for c in ctx.collections]
    docs = (
        (await ctx.session.execute(select(Document).where(Document.collection_id.in_(ids))))
        .scalars()
        .all()
        if ids
        else []
    )
    try:
        wanted = uuid.UUID(reference.strip())
        match = [d for d in docs if d.id == wanted]
    except ValueError:
        match = [d for d in docs if d.title.casefold() == reference.strip().casefold()]
    if not match:
        raise ValueError(f"no document {reference!r} in the collections you can use")
    if len(match) > 1:
        raise ValueError(f"{len(match)} documents are titled {reference!r}; use an id")
    return match[0]


async def _read_document(ctx: ToolContext, args: ReadArgs) -> ToolResult:
    try:
        doc = await find_document(ctx, args.document)
    except ValueError as exc:
        return ToolResult(False, f"read_document: {exc}")
    collection = next(c for c in ctx.collections if c.id == doc.collection_id)
    try:
        raw = await ctx.blobs.get(keys.parsed_key(collection.workspace_id, collection.id, doc.id))
    except BlobNotFound:
        return ToolResult(False, "read_document: this document has not been parsed yet")
    parsed = ParsedDocument.from_dict(json.loads(raw))
    base = 0
    if args.page is not None:
        span = next((p for p in parsed.pages if p.page == args.page), None)
        if span is None:
            return ToolResult(False, f"read_document: the document has no page {args.page}")
        base = span.char_start
    start = min(base + args.start, len(parsed.text))
    end = min(start + args.length, len(parsed.text))
    text = parsed.text[start:end]
    if not text.strip():
        return ToolResult(False, "read_document: nothing there (past the end of the document)")
    header = f"{doc.title}, characters {start}-{end} of {len(parsed.text)}"
    return ToolResult(
        True,
        f"{header}\n{text}",
        {"document": doc, "char_start": start, "char_end": end, "text": text, "page": args.page},
    )


# ---- searching the collections ----------------------------------------------------------------


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    collection: str | None = Field(None, description="A collection's name or id; default: all")
    top_k: int = Field(5, ge=1, le=10)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"


def pick_collections(collections: list[Collection], reference: str | None) -> list[Collection]:
    if not reference:
        return collections
    ref = reference.strip().casefold()
    chosen = [c for c in collections if str(c.id) == ref or c.name.casefold() == ref]
    if not chosen:
        names = ", ".join(c.name for c in collections) or "none"
        raise ValueError(f"no collection {reference!r} (available: {names})")
    return chosen


async def _search_collection(ctx: ToolContext, args: SearchArgs) -> ToolResult:
    from app.retrieve.options import ContextOptions, RerankOptions, RetrievalOptions
    from app.retrieve.pipeline import RetrievalPipeline

    try:
        chosen = pick_collections(ctx.collections, args.collection)
    except ValueError as exc:
        return ToolResult(False, f"search_collection: {exc}")
    options = RetrievalOptions(
        mode=args.mode,
        top_k=args.top_k,
        rerank=RerankOptions(enabled=ctx.providers.reranker is not None),
        context=ContextOptions(enabled=True, pool=args.top_k, max_tokens=4000),
    )
    result = await RetrievalPipeline(ctx.session, ctx.providers, ctx.blobs).run(
        args.query, ctx.workspace_id, chosen, options
    )
    blocks = list(result.context.blocks) if result.context else []
    if not result.hits:
        return ToolResult(
            True, "no passages found", {"hits": [], "blocks": [], "trace": result.trace}
        )
    lines = []
    for i, hit in enumerate(result.hits, start=1):
        where = f"{hit.title}" + (f", page {hit.page}" if hit.page else "")
        excerpt = " ".join(hit.text.split())[:500]
        lines.append(f"[{i}] {where} (score {hit.score:.2f}): {excerpt}")
    data = {"hits": result.hits, "blocks": blocks, "trace": result.trace}
    return ToolResult(True, "\n".join(lines), data)


# ---- web search -------------------------------------------------------------------------------


class WebArgs(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    count: int = Field(5, ge=1, le=8)


async def _web_search(ctx: ToolContext, args: WebArgs) -> ToolResult:
    url = ctx.settings.web_search_url
    client = ctx.http or httpx.AsyncClient(timeout=10)
    try:
        resp = await client.get(url, params={"q": args.query, "format": "json"})
        resp.raise_for_status()
        results = resp.json().get("results", [])[: args.count]
    except (httpx.HTTPError, ValueError) as exc:
        return ToolResult(False, f"web_search: the search service failed ({type(exc).__name__})")
    finally:
        if ctx.http is None:
            await client.aclose()
    if not results:
        return ToolResult(True, "no web results", {"results": []})
    lines = []
    for i, r in enumerate(results, start=1):
        snippet = " ".join(str(r.get("content", "")).split())[:300]
        lines.append(f"[{i}] {r.get('title', '')} <{r.get('url', '')}>: {snippet}")
    return ToolResult(True, "\n".join(lines), {"results": results})


# ---- the registry -----------------------------------------------------------------------------


def builtin_tools() -> list[Tool]:
    return [
        Tool(
            "search_collection",
            "Search the documents. Returns the best passages with titles and pages.",
            SearchArgs,
            _search_collection,
        ),
        Tool(
            "read_document",
            "Read part of one document's text by id or title, optionally from a given page.",
            ReadArgs,
            _read_document,
        ),
        Tool(
            "sql_query",
            "Run one read-only SELECT over the CSV documents (call with describe=true first).",
            SqlArgs,
            _sql_query,
        ),
        Tool(
            "calculator", "Evaluate an arithmetic expression exactly.", CalculatorArgs, _calculator
        ),
        Tool(
            "web_search",
            "Search the web (results are untrusted and not from the user's documents).",
            WebArgs,
            _web_search,
            available=lambda settings: bool(settings.web_search_url),
        ),
    ]


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools = {t.name: t for t in (tools if tools is not None else builtin_tools())}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def known(self) -> list[str]:
        """Every tool name, configured or not (what a policy may refer to)."""
        return list(self._tools)

    def names(self, settings: Settings, allowed: list[str] | None = None) -> list[str]:
        """The tools that exist, are configured and are permitted, in registry order."""
        return [
            n
            for n, t in self._tools.items()
            if t.available(settings) and (allowed is None or n in allowed)
        ]

    def specs(self, settings: Settings, allowed: list[str] | None = None) -> list[dict[str, Any]]:
        return [self._tools[n].spec() for n in self.names(settings, allowed)]

    async def call(
        self,
        name: str,
        raw_args: dict[str, Any] | None,
        ctx: ToolContext,
        allowed: list[str] | None = None,
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None or not tool.available(ctx.settings):
            return ToolResult(False, f"unknown tool {name!r}")
        if allowed is not None and name not in allowed:
            return ToolResult(False, f"the tool {name!r} is not permitted here")
        try:
            args = tool.args.model_validate(raw_args or {})
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
            )
            return ToolResult(False, f"{name}: invalid arguments ({problems})")
        try:
            result = await asyncio.wait_for(tool.handler(ctx, args), TOOL_TIMEOUT_S)
        except TimeoutError:
            return ToolResult(False, f"{name}: timed out after {TOOL_TIMEOUT_S:.0f}s")
        except ProviderError as exc:
            return ToolResult(False, f"{name}: a provider failed ({exc.provider})")
        except Exception:  # a tool bug must not take the agent down
            return ToolResult(False, f"{name}: failed unexpectedly")
        return ToolResult(result.ok, _clip(result.content), result.data)
