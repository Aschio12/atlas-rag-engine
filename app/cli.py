"""The `atlas` command (Phase 6.4).

    atlas eval run      --suite benchmarks/suites/kestrel-docs \
                        --config benchmarks/configs/hybrid-rerank.yaml
    atlas eval run      --workspace <id> --set <name> --config ...        (stores an EvalRun)
    atlas eval ablate   --suite ... --matrix benchmarks/matrices/readme.yaml
    atlas eval gate     --report report.json --baseline benchmarks/baselines/smoke.json
    atlas eval baseline --report report.json --out benchmarks/baselines/smoke.json
    atlas eval compare  base.json head.json
    atlas eval validate --suite ...
    atlas eval generate --suite ... --out drafts.jsonl --count 20 --use-env
    atlas eval import   --workspace <id> --name <set> --file golden.jsonl
    atlas demo seed     (the sample corpus and golden set, into the configured database)

By default everything runs in a throwaway in-memory workspace with the deterministic fake
providers (fast, no services, small memory). `--use-env` uses the providers configured in the
environment instead. Exit status is 0 on success; `gate` exits 1 when the gate fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from app.eval import compare as compare_mod
from app.eval import gate as gate_mod
from app.eval import golden
from app.eval.ablate import load_matrix, run_matrix
from app.eval.config import load_config
from app.eval.suite import Suite, load_suite, run_suite


def _say(text: str) -> None:
    print(text, flush=True)


def _write(path: Path | None, text: str) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _suite(path: Path) -> Suite:
    suite = load_suite(path)
    problems = suite.problems()
    if problems:
        raise ValueError("the golden set does not match its corpus:\n  " + "\n  ".join(problems))
    return suite


async def _progress(done: int, total: int) -> None:
    if done == total or done % 10 == 0:
        print(f"  {done}/{total} questions", file=sys.stderr, flush=True)


# ---- commands -------------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.workspace:
        return asyncio.run(_run_stored(args, config))
    suite = _suite(args.suite)
    report = asyncio.run(
        run_suite(
            suite, config, smoke=args.smoke, reviewed_only=args.reviewed_only,
            use_env=args.use_env, progress=_progress,
        )
    )  # fmt: skip
    markdown = report.to_markdown()
    _say(markdown)
    _write(args.out, markdown)
    _write(args.json, json.dumps(report.to_dict(), indent=2) + "\n")
    return 0


async def _run_stored(args: argparse.Namespace, config) -> int:
    from sqlalchemy import select

    from app.core.config import Settings
    from app.db.models import GoldenSet
    from app.eval import service
    from app.main import create_app

    if not args.set:
        raise ValueError("--set is required with --workspace")
    app = create_app(Settings())
    try:
        workspace_id = uuid.UUID(args.workspace)
        async with app.state.sessionmaker() as session:
            found = (
                await session.execute(
                    select(GoldenSet).where(
                        GoldenSet.workspace_id == workspace_id, GoldenSet.name == args.set
                    )
                )
            ).scalar_one_or_none()
        if found is None:
            raise ValueError(f"the workspace has no golden set named {args.set!r}")
        run_id = await service.start_run(
            app.state.sessionmaker, workspace_id=workspace_id, golden_set=found, config=config,
            created_by=None,
            options={"smoke": args.smoke, "reviewed_only": args.reviewed_only},
        )  # fmt: skip
        await service.execute_run(
            app.state.sessionmaker, app.state.providers, app.state.blobs, app.state.settings, run_id
        )
        from app.db.models import EvalRun, EvalStatus

        async with app.state.sessionmaker() as session:
            run = await session.get(EvalRun, run_id)
        if run is None or run.status != EvalStatus.COMPLETED:
            _say(f"The evaluation failed: {run.error if run else 'the run disappeared'}")
            return 1
        _say(f"Evaluation {run_id} completed and stored.")
        report = run.report or {}
        _write(args.json, json.dumps(report, indent=2) + "\n")
        return 0
    finally:
        await app.state.engine.dispose()


def cmd_ablate(args: argparse.Namespace) -> int:
    suite = _suite(args.suite)
    matrix = load_matrix(args.matrix)
    cells = len(matrix.cells())

    async def on_cell(done: int, total: int, name: str) -> None:
        print(f"  cell {done}/{total}: {name}", file=sys.stderr, flush=True)

    _say(f"{cells} configurations on {len(suite.select(smoke=args.smoke))} questions")
    result = asyncio.run(
        run_matrix(matrix, suite, smoke=args.smoke, reviewed_only=args.reviewed_only,
                   use_env=args.use_env, on_cell=on_cell)
    )  # fmt: skip
    markdown = result.to_markdown(sort_by=args.sort)
    _say(markdown)
    _write(args.out, markdown)
    _write(args.json, json.dumps(result.to_dict(), indent=2) + "\n")
    return 0


def _report(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["metrics"], data["meta"], data["config"], data["counts"]  # noqa: B018
        return data
    except (OSError, ValueError, KeyError):
        raise ValueError(
            f"{path} is not an evaluation report (JSON from `atlas eval run`)"
        ) from None


def cmd_gate(args: argparse.Namespace) -> int:
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    result = gate_mod.check(_report(args.report), baseline)
    markdown = result.to_markdown()
    _say(markdown)
    _write(args.out, markdown)
    return 0 if result.ok else 1


def cmd_baseline(args: argparse.Namespace) -> int:
    baseline = gate_mod.make_baseline(_report(args.report))
    _write(args.out, json.dumps(baseline, indent=2) + "\n")
    _say(
        f"Wrote {args.out} ({len(baseline['metrics'])} metrics, {baseline['questions']} questions)"
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    a, b = _report(args.base), _report(args.head)
    _say(compare_mod.to_markdown(compare_mod.compare(a, b), args.base.stem, args.head.stem))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    problems = suite.problems()
    summary = golden.summarise(suite.items)
    _say(json.dumps(summary, indent=2))
    if problems:
        _say("\nProblems:\n  " + "\n  ".join(problems))
        return 1
    _say("\nEvery evidence phrase is in the document it names.")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from app.eval.generate import generate_items
    from app.eval.scratch import scratch_env

    suite = load_suite(args.suite)
    config = load_config(args.config)

    async def go():
        async with scratch_env(suite.corpus, config, use_env=args.use_env) as env:
            return await generate_items(
                env, args.count, multi=args.multi, seed=args.seed, prefix=args.prefix
            )

    items, rejected = asyncio.run(go())
    if not items:
        _say("The model produced no usable questions (use --use-env with a real model).")
        return 1
    _write(args.out, golden.dump_lines(items))
    _say(
        f"Wrote {len(items)} draft questions to {args.out}; {rejected} drafts were rejected. "
        "All are marked unreviewed: read them, fix the references, then set reviewed to true."
    )
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    return asyncio.run(_import(args))


async def _import(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from app.core.config import Settings
    from app.db.models import GoldenSet
    from app.eval import service
    from app.main import create_app

    items = golden.load_items(args.file)
    app = create_app(Settings())
    try:
        async with app.state.sessionmaker() as session:
            workspace_id = uuid.UUID(args.workspace)
            found = (
                await session.execute(
                    select(GoldenSet).where(
                        GoldenSet.workspace_id == workspace_id, GoldenSet.name == args.name
                    )
                )
            ).scalar_one_or_none()
            if found is None:
                found = GoldenSet(id=uuid.uuid4(), workspace_id=workspace_id, name=args.name)
                session.add(found)
                await session.flush()
            count = await service.add_items(session, found, items, replace=args.replace)
            await session.commit()
        _say(f"Imported {count} questions into {args.name!r}.")
        return 0
    finally:
        await app.state.engine.dispose()


def cmd_seed(args: argparse.Namespace) -> int:
    from app.core.config import Settings
    from app.demo.seed import DEFAULT_PASSWORD, seed

    settings = Settings()
    if settings.app_env == "prod" and args.password == DEFAULT_PASSWORD:
        raise ValueError("choose a private password (--password or DEMO_PASSWORD) in production")
    if settings.vector_store == "memory":
        raise ValueError("VECTOR_STORE=memory is lost when this command ends; use qdrant")
    if bool(args.visitor_email) != bool(args.visitor_password):
        raise ValueError("a visitor needs both --visitor-email and --visitor-password")
    result = asyncio.run(
        seed(
            settings,
            _suite(args.suite),
            email=args.email,
            password=args.password,
            visitor_email=args.visitor_email,
            visitor_password=args.visitor_password,
            say=_say,
        )
    )
    _say(
        f"Demo ready: {result.documents} documents and {result.questions} golden questions "
        f"in the workspace {result.workspace!r}. Sign in as {args.visitor_email or args.email}."
    )
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from app.mcp_bridge import bridge

    key = args.key or os.environ.get("ATLAS_API_KEY", "")
    if not key:
        raise ValueError("an API key is needed: --key or ATLAS_API_KEY")
    return bridge(args.url, key)


# ---- the parser -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas", description="Atlas command line")
    top = parser.add_subparsers(dest="group", required=True)
    ev = top.add_parser("eval", help="evaluate retrieval and answers").add_subparsers(
        dest="command", required=True
    )

    def common(p: argparse.ArgumentParser, suite: bool = True) -> None:
        if suite:
            p.add_argument("--suite", type=Path, help="a suite folder (suite.yaml) or file")
        p.add_argument("--smoke", action="store_true", help="only the questions marked smoke")
        p.add_argument("--reviewed-only", action="store_true", help="skip unreviewed questions")
        p.add_argument("--use-env", action="store_true", help="use the configured providers")

    run = ev.add_parser("run", help="evaluate one configuration")
    common(run)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--workspace", help="evaluate this workspace's collections and store the run")
    run.add_argument("--set", help="golden set name (with --workspace)")
    run.add_argument("--out", type=Path, help="write the Markdown report here")
    run.add_argument("--json", type=Path, help="write the JSON report here")
    run.set_defaults(func=cmd_run)

    ab = ev.add_parser("ablate", help="evaluate every combination in a matrix")
    common(ab)
    ab.add_argument("--matrix", type=Path, required=True)
    ab.add_argument("--sort", default="mrr", help="metric to sort the table by")
    ab.add_argument("--out", type=Path)
    ab.add_argument("--json", type=Path)
    ab.set_defaults(func=cmd_ablate)

    gate = ev.add_parser("gate", help="fail if a report is worse than the baseline")
    gate.add_argument("--report", type=Path, required=True)
    gate.add_argument("--baseline", type=Path, required=True)
    gate.add_argument("--out", type=Path)
    gate.set_defaults(func=cmd_gate)

    base = ev.add_parser("baseline", help="make a baseline from a report")
    base.add_argument("--report", type=Path, required=True)
    base.add_argument("--out", type=Path, required=True)
    base.set_defaults(func=cmd_baseline)

    cmp = ev.add_parser("compare", help="show how two reports differ")
    cmp.add_argument("base", type=Path)
    cmp.add_argument("head", type=Path)
    cmp.set_defaults(func=cmd_compare)

    val = ev.add_parser("validate", help="check a golden set against its corpus")
    val.add_argument("--suite", type=Path, required=True)
    val.set_defaults(func=cmd_validate)

    gen = ev.add_parser("generate", help="draft questions with a model (unreviewed)")
    gen.add_argument("--suite", type=Path, required=True)
    gen.add_argument("--config", type=Path, required=True)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--count", type=int, default=10)
    gen.add_argument("--multi", type=int, default=0, help="also this many two-passage questions")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--prefix", default="g")
    gen.add_argument("--use-env", action="store_true")
    gen.set_defaults(func=cmd_generate)

    imp = ev.add_parser("import", help="load a golden set file into a workspace")
    imp.add_argument("--workspace", required=True)
    imp.add_argument("--name", required=True)
    imp.add_argument("--file", type=Path, required=True)
    imp.add_argument("--replace", action="store_true")
    imp.set_defaults(func=cmd_import)

    demo = top.add_parser("demo", help="sample data").add_subparsers(dest="command", required=True)
    seed = demo.add_parser("seed", help="load the sample corpus and golden set")
    seed.add_argument("--suite", type=Path, default=Path("benchmarks/suites/kestrel-docs"))
    seed.add_argument("--email", default=os.environ.get("DEMO_EMAIL") or "demo@example.com")
    seed.add_argument("--password", default=os.environ.get("DEMO_PASSWORD") or "demo-pass-123")
    seed.add_argument(
        "--visitor-email",
        default=os.environ.get("DEMO_VISITOR_EMAIL") or None,
        help="also make a read-only account (for a public demo)",
    )
    seed.add_argument("--visitor-password", default=os.environ.get("DEMO_VISITOR_PASSWORD") or None)
    seed.set_defaults(func=cmd_seed)

    mcp = top.add_parser("mcp", help="connect a stdio MCP client to a running Atlas")
    mcp.add_argument("--url", default="http://localhost:8000")
    mcp.add_argument("--key", help="an Atlas API key (default: the ATLAS_API_KEY variable)")
    mcp.set_defaults(func=cmd_mcp)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = getattr(args, "command", None)  # `atlas mcp` has no sub-command
    if command in ("run", "ablate") and not (args.suite or getattr(args, "workspace", None)):
        build_parser().error("--suite is required")
    try:
        return args.func(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"atlas: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
