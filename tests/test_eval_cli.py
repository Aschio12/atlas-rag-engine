"""The `atlas` command: every subcommand, its files, and its exit status."""

import asyncio
import json

import pytest
from eval_helpers import CONFIG_YAML, RAW, write_config, write_suite

from app.cli import build_parser, main


@pytest.fixture
def suite(tmp_path):
    return write_suite(tmp_path / "suite")


@pytest.fixture
def cfg(tmp_path):
    return write_config(tmp_path / "config.yaml")


def run(*argv):
    return main(list(argv))


def test_validate_reports_the_golden_set_and_checks_it_against_the_corpus(suite, capsys):
    assert run("eval", "validate", "--suite", str(suite)) == 0
    out = capsys.readouterr().out
    assert '"questions": 4' in out and "Every evidence phrase is in the document it names." in out
    broken = [
        {**RAW[0], "evidence": [{"document": "billing", "contains": "refund within 90 days"}]}
    ]
    (suite / "golden.jsonl").write_text(json.dumps(broken[0]) + "\n")
    assert run("eval", "validate", "--suite", str(suite)) == 1
    assert "does not contain 'refund within 90 days'" in capsys.readouterr().out


def test_run_writes_markdown_and_json_reports(suite, cfg, tmp_path, capsys):
    md, js = tmp_path / "out" / "report.md", tmp_path / "out" / "report.json"
    code = run(
        "eval",
        "run",
        "--suite",
        str(suite),
        "--config",
        str(cfg),
        "--out",
        str(md),
        "--json",
        str(js),
    )
    assert code == 0
    text = md.read_text()
    assert text.startswith("# Evaluation: tiny / tiny-hybrid") and "## Retrieval" in text
    assert capsys.readouterr().out.startswith("# Evaluation: tiny")
    data = json.loads(js.read_text())
    assert data["counts"]["questions"] == 4 and data["config"]["name"] == "tiny-hybrid"
    assert {i["id"] for i in data["items"]} == {"a1", "a2", "a3", "u1"} and data["metrics"][
        "mrr"
    ] > 0


def test_run_can_be_limited_to_the_smoke_or_reviewed_questions(suite, cfg, tmp_path):
    for flag, expected in (("--smoke", 3), ("--reviewed-only", 3)):
        js = tmp_path / f"{flag}.json"
        assert (
            run("eval", "run", "--suite", str(suite), "--config", str(cfg), flag, "--json", str(js))
            == 0
        )
        assert json.loads(js.read_text())["counts"]["questions"] == expected


def test_run_refuses_a_golden_set_that_does_not_match_its_corpus(suite, cfg, capsys):
    bad = {**RAW[0], "evidence": [{"document": "nowhere", "contains": "x y z"}]}
    (suite / "golden.jsonl").write_text(json.dumps(bad) + "\n")
    assert run("eval", "run", "--suite", str(suite), "--config", str(cfg)) == 2
    assert "no document named 'nowhere'" in capsys.readouterr().err


def test_mistakes_are_reported_in_one_line_with_status_2(tmp_path, cfg, capsys):
    assert run("eval", "run", "--suite", str(tmp_path / "missing"), "--config", str(cfg)) == 2
    assert "atlas: no suite.yaml" in capsys.readouterr().err
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nretrieval: {top_k: 0}\n")
    assert run("eval", "validate", "--suite", str(tmp_path)) == 2
    assert run("eval", "run", "--suite", str(tmp_path), "--config", str(bad)) == 2
    assert "bad.yaml" in capsys.readouterr().err


def test_a_suite_or_workspace_is_required_for_run_and_ablate(cfg):
    with pytest.raises(SystemExit):
        run("eval", "run", "--config", str(cfg))
    with pytest.raises(SystemExit):
        run("eval", "ablate", "--matrix", str(cfg))


def test_baseline_gate_and_compare_work_together(suite, cfg, tmp_path, capsys):
    report, base = tmp_path / "report.json", tmp_path / "baseline.json"
    assert (
        run("eval", "run", "--suite", str(suite), "--config", str(cfg), "--json", str(report)) == 0
    )
    assert run("eval", "baseline", "--report", str(report), "--out", str(base)) == 0
    assert json.loads(base.read_text())["questions"] == 4
    capsys.readouterr()
    assert (
        run(
            "eval",
            "gate",
            "--report",
            str(report),
            "--baseline",
            str(base),
            "--out",
            str(tmp_path / "g.md"),
        )
        == 0
    )
    assert "Regression gate: passed" in capsys.readouterr().out
    assert (tmp_path / "g.md").read_text().startswith("# Regression gate: passed")
    worse = json.loads(report.read_text())
    worse["metrics"]["mrr"] = 0.0
    worse_path = tmp_path / "worse.json"
    worse_path.write_text(json.dumps(worse))
    assert (
        run("eval", "gate", "--report", str(worse_path), "--baseline", str(base)) == 1
    )  # fails the build
    assert "FAILED" in capsys.readouterr().out
    assert run("eval", "compare", str(report), str(worse_path)) == 0
    table = capsys.readouterr().out
    assert "| mrr |" in table and "worse" in table


def test_a_file_that_is_not_a_report_is_rejected(tmp_path, capsys):
    junk = tmp_path / "junk.json"
    junk.write_text('{"hello": 1}')
    assert run("eval", "baseline", "--report", str(junk), "--out", str(tmp_path / "b.json")) == 2
    assert "is not an evaluation report" in capsys.readouterr().err


def test_ablate_prints_and_writes_the_table(suite, tmp_path, capsys):
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        "name: tiny\n"
        "base: {retrieval: {top_k: 5}, chunking: {target_tokens: 64, overlap_tokens: 8,\n"
        "  max_tokens: 128}}\n"
        "axes:\n  retriever:\n    dense: {retrieval: {mode: dense}}\n"
        "    hybrid: {retrieval: {mode: hybrid}}\n"
    )
    out, js = tmp_path / "ablation.md", tmp_path / "ablation.json"
    code = run(
        "eval",
        "ablate",
        "--suite",
        str(suite),
        "--matrix",
        str(matrix),
        "--out",
        str(out),
        "--json",
        str(js),
        "--sort",
        "recall@5",
    )
    assert code == 0
    assert "2 configurations on 4 questions" in capsys.readouterr().out
    assert (
        "Sorted by recall@5." in out.read_text() and len(json.loads(js.read_text())["cells"]) == 2
    )


def test_generate_says_so_when_the_fake_model_cannot_draft(suite, cfg, tmp_path, capsys):
    out = tmp_path / "drafts.jsonl"
    assert (
        run("eval", "generate", "--suite", str(suite), "--config", str(cfg), "--out", str(out)) == 1
    )
    assert "no usable questions" in capsys.readouterr().out and not out.exists()


def test_the_parser_knows_every_command():
    parser = build_parser()
    for argv in (
        ["eval", "run", "--config", "c"],
        ["eval", "ablate", "--matrix", "m"],
        ["eval", "gate", "--report", "r", "--baseline", "b"],
        ["eval", "baseline", "--report", "r", "--out", "o"],
        ["eval", "compare", "a", "b"],
        ["eval", "validate", "--suite", "s"],
        ["eval", "generate", "--suite", "s", "--config", "c", "--out", "o"],
        ["eval", "import", "--workspace", "w", "--name", "n", "--file", "f"],
    ):  # fmt: skip
        assert parser.parse_args(argv).func


# ---- against a database (stores an EvalRun) -------------------------------------------------


def test_a_golden_set_can_be_imported_and_evaluated_against_a_workspace_and_is_stored(
    tmp_path, monkeypatch, capsys
):
    from app.core.config import Settings
    from app.db.base import Base
    from app.db.models import Collection, EvalRun, EvalStatus, GoldenItem, User, Workspace
    from app.main import create_app

    db = tmp_path / "atlas.db"
    for key, value in {
        "APP_ENV": "test", "DATABASE_URL": f"sqlite+aiosqlite:///{db}", "LLM_PROVIDER": "fake",
        "EMBED_PROVIDER": "fake", "RERANK_PROVIDER": "fake", "VECTOR_STORE": "memory",
        "JWT_SECRET": "x" * 40, "WORKER_ENABLED": "false", "OCR_ENABLED": "false",
        "STORAGE_DIR": str(tmp_path / "blobs"), "LOG_LEVEL": "WARNING",
    }.items():  # fmt: skip
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)  # no .env file is picked up

    async def prepare():
        import uuid

        app = create_app(Settings())
        async with app.state.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with app.state.sessionmaker() as s:
            user = User(id=uuid.uuid4(), email="a@example.com", password_hash="x")
            ws = Workspace(id=uuid.uuid4(), name="W", slug="w", owner_id=user.id)
            s.add_all([user, ws])
            await s.flush()
            s.add(
                Collection(
                    id=uuid.uuid4(), workspace_id=ws.id, name="docs", embed_model="fake-embed"
                )
            )
            await s.commit()
            wid = str(ws.id)
        await app.state.engine.dispose()
        return wid

    wid = asyncio.run(prepare())
    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(json.dumps(r) + "\n" for r in RAW))
    assert run("eval", "import", "--workspace", wid, "--name", "tiny", "--file", str(golden)) == 0
    assert "Imported 4 questions into 'tiny'" in capsys.readouterr().out
    assert (
        run("eval", "import", "--workspace", wid, "--name", "tiny", "--file", str(golden)) == 2
    )  # ids clash
    assert (
        run(
            "eval",
            "import",
            "--workspace",
            wid,
            "--name",
            "tiny",
            "--file",
            str(golden),
            "--replace",
        )
        == 0
    )
    cfgfile = tmp_path / "c.yaml"
    cfgfile.write_text(
        "name: stored\nretrieval: {mode: hybrid, top_k: 5}\nanswer: {enabled: false}\n"
    )
    report = tmp_path / "report.json"
    assert (
        run(
            "eval",
            "run",
            "--workspace",
            wid,
            "--set",
            "tiny",
            "--config",
            str(cfgfile),
            "--json",
            str(report),
        )
        == 0
    )
    assert "completed and stored" in capsys.readouterr().out
    assert json.loads(report.read_text())["counts"]["questions"] == 4
    assert run("eval", "run", "--workspace", wid, "--set", "ghost", "--config", str(cfgfile)) == 2
    assert run("eval", "run", "--workspace", wid, "--config", str(cfgfile)) == 2  # --set is needed

    async def stored():
        app = create_app(Settings())
        from sqlalchemy import func, select

        async with app.state.sessionmaker() as s:
            runs = list((await s.execute(select(EvalRun))).scalars())
            items = (await s.execute(select(func.count()).select_from(GoldenItem))).scalar_one()
        await app.state.engine.dispose()
        return runs, items

    runs, items = asyncio.run(stored())
    assert (
        items == 4
        and len(runs) == 1
        and runs[0].status == EvalStatus.COMPLETED
        and runs[0].suite == "tiny"
    )
    assert runs[0].report["counts"]["questions"] == 4 and runs[0].progress == 100 and CONFIG_YAML
