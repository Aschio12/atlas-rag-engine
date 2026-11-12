import asyncio
import sqlite3
import time
import uuid

import httpx
import pytest
from answer_helpers import add_doc
from pydantic import BaseModel

from app.agents import tools as T
from app.agents.tools import (
    CalculatorError,
    SqlError,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    build_database,
    calculate,
    identifier,
    markdown_table,
    parse_table,
    run_select,
)
from app.providers.errors import ProviderError
from app.retrieve.scope import resolve_collections

SALES = (
    "region,product,units,revenue\n"
    "EMEA,Alpha,10,1200.50\nEMEA,Beta,5,300\nAPAC,Alpha,7,\nAPAC,Beta,12,2400.25\n"
)

# ---- calculator -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2 ** 10", 1024),
        ("2 ^ 3", 8),
        ("10 / 4", 2.5),
        ("10 // 4", 2),
        ("10 % 4", 2),
        ("-5 + +3", -2),
        ("1,200 * 2", 2400),
        ("1200 × 0.5", 600),
        ("sqrt(144)", 12),
        ("round(3.14159, 2)", 3.14),
        ("max(1, 5, 3) - min(4, 2)", 3),
        ("abs(-7.5)", 7.5),
        ("floor(2.9) + ceil(2.1)", 5),
        ("pi * 2", 6.283185307179586),
        ("log10(1000)", 3),
    ],
)
def test_calculator_evaluates_arithmetic(expression, expected):
    assert calculate(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad",
    [
        "1 / 0",
        "5 % 0",
        "2 ** 1000",
        "10 ** 7 ** 7",
        "__import__('os').system('ls')",
        "open('/etc/passwd')",
        "(1).__class__",
        "x + 1",
        "'a' * 3",
        "[1, 2]",
        "lambda: 1",
        "1 +",
        "",
        "sqrt(-1)",
        "log(0)",
        "1e308 * 10",
        "9" * 201,
        "True + 1",
        "abs(x=1)",
        "min()",
        "round(1, 2, 3)",
    ],
)
def test_calculator_rejects_everything_else(bad):
    with pytest.raises(CalculatorError):
        calculate(bad)


# ---- the sql sandbox --------------------------------------------------------------------------


def test_a_csv_becomes_typed_columns():
    columns, types, rows = parse_table(SALES.encode())
    assert columns == ["region", "product", "units", "revenue"]
    assert types == ["TEXT", "TEXT", "INTEGER", "REAL"]
    assert rows[0] == ("EMEA", "Alpha", 10, 1200.5) and rows[2][3] is None  # blank cell -> NULL


def test_other_delimiters_odd_headers_and_ragged_rows_are_handled():
    columns, types, rows = parse_table(b"Unit Price;Unit Price;2024\n1,5;2;x\n3;4\n")
    assert columns == ["unit_price", "unit_price_2", "col_2024"] and len(rows) == 2
    assert rows[1][2] is None


@pytest.mark.parametrize("data", [b"only a header\n", b"", b"\n\n"])
def test_a_table_without_rows_is_an_error(data):
    with pytest.raises(SqlError):
        parse_table(data)


def test_identifiers_are_sanitised_and_made_unique():
    taken: set[str] = set()
    assert identifier("Sales 2024!", taken) == "sales_2024"
    assert identifier("sales 2024", taken) == "sales_2024_2"
    assert identifier("123", taken, "table") == "table_123" and identifier("---", taken) == "col"


@pytest.fixture
def db():
    conn = build_database({"sales": parse_table(SALES.encode())})
    yield conn
    conn.close()


def test_a_select_runs_and_returns_columns_and_rows(db):
    columns, rows, truncated = run_select(
        db, "SELECT region, SUM(units) AS total FROM sales GROUP BY region ORDER BY region;"
    )
    assert columns == ["region", "total"] and rows == [("APAC", 19), ("EMEA", 15)] and not truncated


def test_a_cte_is_allowed(db):
    _, rows, _ = run_select(db, "WITH t AS (SELECT units FROM sales) SELECT MAX(units) FROM t")
    assert rows == [(12,)]


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO sales VALUES ('x','y',1,1)",
        "UPDATE sales SET units = 0",
        "DELETE FROM sales",
        "DROP TABLE sales",
        "CREATE TABLE evil (a)",
        "ALTER TABLE sales ADD COLUMN x",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "PRAGMA table_info(sales)",
        "VACUUM",
        "SELECT 1; DROP TABLE sales",
        "SELECT 1; SELECT 2",
        "EXPLAIN SELECT 1",
        "",
        "   ;  ",
        "SELECT * FROM missing_table",
        "SELECT nope FROM sales",
        "SELECT load_extension('x')",
    ],
)
def test_the_sandbox_allows_reading_and_nothing_else(db, sql):
    with pytest.raises(SqlError):
        run_select(db, sql)
    assert run_select(db, "SELECT COUNT(*) FROM sales")[1] == [(4,)]  # still intact


def test_results_are_capped(db):
    _, rows, truncated = run_select(
        db,
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 500) "
        "SELECT i FROM n",
        limit=50,
    )
    assert len(rows) == 50 and truncated is True


def test_a_runaway_query_is_stopped(db):
    started = time.monotonic()
    with pytest.raises(SqlError, match="too long"):
        run_select(
            db,
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT COUNT(*) FROM n",
            timeout_s=0.3,
        )
    assert time.monotonic() - started < 3


def test_markdown_tables_escape_pipes_and_nulls():
    text = markdown_table(["a", "b"], [("x|y", None), (1, "line\nbreak")])
    assert text.splitlines() == ["| a | b |", "|---|---|", "| x\\|y |  |", "| 1 | line break |"]


def test_the_authoriser_is_what_blocks_writes():
    conn = build_database({"t": (["a"], ["INTEGER"], [(1,)])})
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM t")
    conn.close()


# ---- tools in a workspace ---------------------------------------------------------------------


@pytest.fixture
async def ctx(client, app, space):
    await add_doc(client, app, space)
    await add_doc(client, app, space, SALES, "Sales 2024.csv", "text/csv")
    async with app.state.sessionmaker() as session:
        collections = await resolve_collections(session, uuid.UUID(space["ws"]), None)
        yield ToolContext(
            session=session,
            providers=app.state.providers,
            blobs=app.state.blobs,
            settings=app.state.settings,
            workspace_id=uuid.UUID(space["ws"]),
            collections=collections,
        )


async def call(ctx, name, args, allowed=None, registry=None):
    return await (registry or ToolRegistry()).call(name, args, ctx, allowed)


async def test_calculator_tool(ctx):
    ok = await call(ctx, "calculator", {"expression": "(1200 * 0.15) / 4"})
    assert ok.ok and ok.content == "(1200 * 0.15) / 4 = 45" and ok.data["value"] == 45
    bad = await call(ctx, "calculator", {"expression": "1/0"})
    assert not bad.ok and "division by zero" in bad.content


async def test_sql_tool_describes_and_queries_the_csv_documents(ctx):
    described = await call(ctx, "sql_query", {"describe": True})
    assert described.ok and described.data["tables"] == ["sales_2024"]
    assert (
        "table sales_2024 (4 rows): region TEXT, product TEXT, units INTEGER, revenue REAL"
        in described.content
    )
    out = await call(
        ctx,
        "sql_query",
        {"sql": "SELECT region, SUM(revenue) r FROM sales_2024 GROUP BY region ORDER BY region"},
    )
    assert out.ok and "| APAC | 2400.25 |" in out.content and "| EMEA | 1500.5 |" in out.content
    assert out.data["tables"] == ["sales_2024"] and out.data["documents"][0].title == "Sales 2024"
    assert out.data["rows"] == [["APAC", 2400.25], ["EMEA", 1500.5]]


async def test_sql_tool_reports_errors_to_the_agent(ctx):
    for sql in ("DROP TABLE sales_2024", "SELECT * FROM nothing", "SELECT 1; SELECT 2"):
        out = await call(ctx, "sql_query", {"sql": sql})
        assert not out.ok and out.content.startswith("sql_query:")
    again = await call(ctx, "sql_query", {"sql": "SELECT COUNT(*) FROM sales_2024"})
    assert again.ok and "4" in again.content  # a rejected query changed nothing


async def test_sql_tool_without_tables(client, app, space):
    await add_doc(client, app, space)  # only a markdown document
    async with app.state.sessionmaker() as session:
        cols = await resolve_collections(session, uuid.UUID(space["ws"]), None)
        c = ToolContext(
            session,
            app.state.providers,
            app.state.blobs,
            app.state.settings,
            uuid.UUID(space["ws"]),
            cols,
        )
        out = await call(c, "sql_query", {"describe": True})
    assert not out.ok and "no CSV documents" in out.content


async def test_read_document_by_title_id_and_page(ctx):
    doc = ctx.collections and (await T.find_document(ctx, "handbook"))
    by_title = await call(ctx, "read_document", {"document": "HANDBOOK", "start": 0, "length": 60})
    assert by_title.ok and by_title.content.startswith("handbook, characters 0-60 of ")
    assert by_title.data["text"].startswith("# Policies") and by_title.data["document"].id == doc.id
    by_id = await call(ctx, "read_document", {"document": str(doc.id), "start": 10, "length": 20})
    assert by_id.data["char_start"] == 10 and by_id.data["char_end"] == 30


async def test_read_document_errors(ctx):
    missing = await call(ctx, "read_document", {"document": "nope"})
    assert not missing.ok and "no document 'nope'" in missing.content
    past = await call(ctx, "read_document", {"document": "handbook", "start": 99999})
    assert not past.ok and "past the end" in past.content
    page = await call(ctx, "read_document", {"document": "handbook", "page": 5})
    assert not page.ok and "no page 5" in page.content
    big = await call(ctx, "read_document", {"document": "handbook", "length": 99999})
    assert not big.ok and "invalid arguments" in big.content


async def test_search_collection_tool(ctx):
    out = await call(ctx, "search_collection", {"query": "refunds within 14 days", "top_k": 3})
    assert out.ok and out.content.startswith("[1] handbook") and out.data["hits"]
    none = await call(ctx, "search_collection", {"query": "zzzyx", "mode": "sparse"})
    assert none.ok and none.content == "no passages found"
    wrong = await call(ctx, "search_collection", {"query": "x", "collection": "nope"})
    assert not wrong.ok and "available:" in wrong.content
    named = await call(
        ctx, "search_collection", {"query": "refunds", "collection": ctx.collections[0].name}
    )
    assert named.ok


# ---- web search -------------------------------------------------------------------------------


def web_ctx(ctx, handler=None, url="http://searx/search"):
    ctx.settings.web_search_url = url
    ctx.http = httpx.AsyncClient(transport=httpx.MockTransport(handler)) if handler else None
    return ctx


async def test_web_search_exists_only_when_configured(ctx):
    reg = ToolRegistry()
    assert "web_search" not in reg.names(ctx.settings)
    assert not (await call(ctx, "web_search", {"query": "x"})).ok
    web_ctx(ctx)
    assert "web_search" in reg.names(ctx.settings)


async def test_web_search_returns_untrusted_snippets(ctx):
    seen = {}

    def handler(req):
        seen["q"], seen["fmt"] = req.url.params["q"], req.url.params["format"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "T1", "url": "http://a", "content": "snippet one"},
                    {"title": "T2", "url": "http://b", "content": "two"},
                ]
            },
        )

    out = await call(web_ctx(ctx, handler), "web_search", {"query": "kestrel cloud", "count": 1})
    assert (
        out.ok
        and out.content == "[1] T1 <http://a>: snippet one"
        and seen == {"q": "kestrel cloud", "fmt": "json"}
    )


async def test_web_search_failures_are_reported(ctx):
    out = await call(web_ctx(ctx, lambda r: httpx.Response(500)), "web_search", {"query": "x"})
    assert not out.ok and "search service failed" in out.content
    out = await call(
        web_ctx(ctx, lambda r: httpx.Response(200, text="not json")), "web_search", {"query": "x"}
    )
    assert not out.ok
    empty = await call(
        web_ctx(ctx, lambda r: httpx.Response(200, json={"results": []})),
        "web_search",
        {"query": "x"},
    )
    assert empty.ok and empty.content == "no web results"


# ---- the registry -----------------------------------------------------------------------------


async def test_specs_describe_every_tool_with_a_json_schema(ctx):
    specs = {s["name"]: s for s in ToolRegistry().specs(ctx.settings)}
    assert set(specs) == {"search_collection", "read_document", "sql_query", "calculator"}
    assert specs["calculator"]["parameters"]["properties"]["expression"]["type"] == "string"
    assert specs["search_collection"]["parameters"]["required"] == ["query"]
    only = ToolRegistry().specs(ctx.settings, allowed=["calculator"])
    assert [s["name"] for s in only] == ["calculator"]


async def test_permissions_are_enforced_per_call(ctx):
    out = await call(ctx, "sql_query", {"describe": True}, allowed=["calculator"])
    assert not out.ok and "not permitted" in out.content
    assert (await call(ctx, "calculator", {"expression": "1+1"}, allowed=["calculator"])).ok
    assert "unknown tool" in (await call(ctx, "rm_rf", {})).content


async def test_invalid_arguments_come_back_as_a_message(ctx):
    out = await call(ctx, "calculator", {})
    assert not out.ok and "invalid arguments" in out.content and "expression" in out.content
    out = await call(ctx, "search_collection", {"query": "x", "top_k": 99})
    assert not out.ok and "top_k" in out.content


class Args(BaseModel):
    pass


async def test_a_failing_tool_never_raises_into_the_agent(ctx, monkeypatch):
    async def slow(c, a):
        await asyncio.sleep(5)

    async def provider(c, a):
        raise ProviderError("llm", "HTTP 500")

    async def bug(c, a):
        raise RuntimeError("secret internal detail")

    async def long(c, a):
        return ToolResult(True, "x" * 20000)

    reg = ToolRegistry(
        [
            Tool("slow", "d", Args, slow),
            Tool("prov", "d", Args, provider),
            Tool("bug", "d", Args, bug),
            Tool("long", "d", Args, long),
        ]
    )
    monkeypatch.setattr(T, "TOOL_TIMEOUT_S", 0.1)
    assert "timed out" in (await call(ctx, "slow", {}, registry=reg)).content
    assert "provider failed (llm)" in (await call(ctx, "prov", {}, registry=reg)).content
    crashed = await call(ctx, "bug", {}, registry=reg)
    assert not crashed.ok and "secret" not in crashed.content and "unexpectedly" in crashed.content
    clipped = await call(ctx, "long", {}, registry=reg)
    assert clipped.ok and len(clipped.content) == 6000 and clipped.content.endswith("…")


async def test_tools_can_be_added_to_a_registry(ctx):
    async def hello(c, a):
        return ToolResult(True, "hi")

    reg = ToolRegistry()
    reg.register(Tool("hello", "says hi", Args, hello))
    assert (await call(ctx, "hello", {}, registry=reg)).content == "hi"
    assert "hello" in reg.names(ctx.settings)
