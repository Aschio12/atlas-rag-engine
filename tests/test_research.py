"""Deep research: the plan, parallel searching, one source list, sections, the assembled report,
budgets, failure and cancellation."""

import asyncio
import re
import uuid

import pytest
from agent_helpers import Scripted, all_irrelevant, finish, get_run, get_runs, runs_url
from answer_helpers import add_doc, add_member, use_llm

from app.agents.research import ResearchOptions
from app.db.models import Role

PLAN = {
    "title": "Policies",
    "questions": ["When are refunds issued?", "Where do orders ship from?"],
}


@pytest.fixture
async def docs(client, app, space):
    await add_doc(client, app, space)
    return space


async def start(client, space, question="Summarise the refund and shipping policies", **body):
    r = await client.post(
        f"/v1/workspaces/{space['ws']}/research",
        json={"question": question, **body},
        headers=space["headers"],
    )
    assert r.status_code == 202, r.text
    return r.json()


async def research(client, app, space, **body):
    started = await start(client, space, **body)
    await finish(app, started["run_id"])
    return await get_run(client, space, started["run_id"])


async def test_starting_returns_at_once_with_where_to_follow_the_job(client, app, docs):
    started = await start(client, docs)
    assert started["status"] == "running"
    assert started["events"] == f"/v1/workspaces/{docs['ws']}/runs/{started['run_id']}/events"
    assert (await get_runs(client, docs, kind="research"))["total"] == 1
    await finish(app, started["run_id"])


async def test_a_question_becomes_sections_with_one_shared_source_list(client, app, docs):
    use_llm(app, Scripted(research_plan=PLAN))
    run = await research(client, app, docs)
    assert run["status"] == "done" and run["progress"] == 100 and run["route"] == "research"
    result = run["result"]
    report = result["answer"]
    assert report.startswith("# Policies")
    assert "## When are refunds issued?" in report and "## Where do orders ship from?" in report
    assert "Refunds are issued within 14 days" in report and "Rotterdam" in report
    assert "## Sources" in report and report.index("## Sources") > report.index("Rotterdam")
    assert (
        result["research"]["questions"] == PLAN["questions"] and result["research"]["skipped"] == []
    )
    assert [s["question"] for s in result["research"]["sections"]] == PLAN["questions"]
    labels = {s["label"] for s in result["sources"]}
    assert labels and all(c["label"] in labels for c in result["citations"])
    assert re.findall(r"\[S\d+\]", report)  # citations survive into the report
    assert result["abstained"] is False and result["confidence"]["level"] in {
        "high",
        "medium",
        "low",
    }


async def test_the_same_passage_gets_one_label_however_many_sections_found_it(client, app, docs):
    use_llm(app, Scripted(research_plan=PLAN))
    run = await research(client, app, docs)
    sources = run["result"]["sources"]
    assert [s["label"] for s in sources] == ["S1"]  # the handbook is one chunk, found twice
    sections = run["result"]["research"]["sections"]
    assert sections[0]["sources"] == sections[1]["sources"] == ["S1"]


async def test_every_step_of_the_job_is_recorded_in_order(client, app, docs):
    use_llm(app, Scripted(research_plan=PLAN))
    run = await research(client, app, docs)
    kinds = [s["kind"] for s in run["steps"]]
    assert kinds[0] == "plan" and kinds.count("search") == 2 and kinds.count("section") == 2
    assert kinds[-1] == "summary" and [s["seq"] for s in run["steps"]] == list(
        range(1, len(kinds) + 1)
    )
    assert "Planned 2 section(s) from the model" in run["steps"][0]["summary"]


async def test_without_a_model_plan_the_questions_own_parts_are_used(client, docs, app):
    run = await research(
        client, app, docs, question="What is the refund window? Where do orders ship from?"
    )
    assert run["result"]["research"]["questions"] == [
        "What is the refund window?",
        "Where do orders ship from?",
    ]
    assert "the question's own parts" in run["steps"][0]["summary"]


async def test_a_single_question_is_researched_as_one_section(client, docs, app):
    run = await research(client, app, docs, question="When are refunds issued?")
    assert len(run["result"]["research"]["questions"]) == 1 and run["status"] == "done"
    assert "## Summary" not in run["result"]["answer"]  # nothing to summarise across


async def test_a_sub_question_with_no_sources_is_reported_as_such(client, app, docs):
    use_llm(
        app,
        Scripted(
            research_plan={
                "title": "T",
                "questions": ["When are refunds issued?", "zebra migration patterns"],
            },
            grade=lambda p: (
                all_irrelevant(p)
                if "zebra" in p
                else {"grades": [{"id": 1, "relevant": True, "score": 0.9}]}
            ),
        ),
    )
    run = await research(client, app, docs)
    result = run["result"]
    assert result["research"]["skipped"] == ["zebra migration patterns"]
    assert "_No relevant sources were found._" in result["answer"]
    assert result["confidence"]["reasons"][-1] == "1 had no relevant sources"


async def test_with_nothing_found_at_all_the_report_abstains(client, app, docs):
    use_llm(app, Scripted(research_plan=PLAN, grade=all_irrelevant))
    run = await research(client, app, docs)
    assert run["status"] == "done" and run["result"]["abstained"] is True
    assert run["result"]["research"]["sections"] == []


async def test_the_option_limits_are_enforced(client, docs):
    for bad in (
        {"max_subquestions": 0},
        {"max_subquestions": 11},
        {"concurrency": 0},
        {"timeout_s": 1},
    ):
        r = await client.post(
            f"/v1/workspaces/{docs['ws']}/research",
            json={"question": "x", "research": bad},
            headers=docs["headers"],
        )
        assert r.status_code == 422
    r = await client.post(
        f"/v1/workspaces/{docs['ws']}/research", json={"question": " "}, headers=docs["headers"]
    )
    assert r.status_code == 422
    assert ResearchOptions().max_subquestions == 5


async def test_the_number_of_sections_is_capped(client, app, docs):
    many = {"title": "T", "questions": [f"What is topic number {i} about?" for i in range(8)]}
    use_llm(app, Scripted(research_plan=many))
    run = await research(client, app, docs, research={"max_subquestions": 3})
    assert len(run["result"]["research"]["questions"]) == 3


async def test_the_model_call_budget_cuts_a_job_short_and_says_so(client, app, docs):
    five = {"title": "T", "questions": [f"When are refunds issued in case {i}?" for i in range(5)]}
    use_llm(app, Scripted(research_plan=five))
    run = await research(client, app, docs, research={"max_llm_calls": 4})
    assert run["status"] == "done"  # a limit never fails the job
    assert any("cut short" in w for w in run["result"]["warnings"])
    assert "model call" in run["result"]["research"]["budget"]["exhausted"]
    assert run["result"]["answer"].startswith("# T")


async def test_searches_run_in_parallel_but_only_a_few_at_a_time(client, app, docs, monkeypatch):
    import app.agents.research as module

    running, peak = 0, 0
    original = module.search_and_grade

    async def watched(**kw):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        try:
            return await original(**kw)
        finally:
            running -= 1

    monkeypatch.setattr(module, "search_and_grade", watched)
    five = {"title": "T", "questions": [f"When are refunds issued in case {i}?" for i in range(5)]}
    use_llm(app, Scripted(research_plan=five))
    run = await research(client, app, docs, research={"concurrency": 2})
    assert run["status"] == "done" and peak == 2


async def test_an_ordinary_failure_marks_the_run_failed_without_leaking_details(
    client, app, docs, monkeypatch
):
    async def boom(*a, **kw):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr("app.api.agents.run_research", boom)
    started = await start(client, docs)
    await finish(app, started["run_id"])
    run = await get_run(client, docs, started["run_id"])
    assert run["status"] == "failed" and "secret" not in run["error"] and run["finished_at"]


async def test_a_model_outage_marks_the_run_failed_with_the_providers_message(client, app, docs):
    from app.providers.errors import ProviderError

    def down(_):
        raise ProviderError("llm", "HTTP 503")

    use_llm(app, Scripted(research_plan=PLAN, answer=down))
    run = await research(client, app, docs)
    assert run["status"] == "failed" and "503" in run["error"]


async def test_a_job_can_be_cancelled_while_it_runs(client, app, docs):
    gate = asyncio.Event()

    async def hang(*a, **kw):
        await gate.wait()

    import app.api.agents as api

    original = api.run_research
    api.run_research = hang
    try:
        started = await start(client, docs)
        await asyncio.sleep(0)
        r = await client.post(
            runs_url(docs, f"/{started['run_id']}/cancel"), headers=docs["headers"]
        )
        assert r.status_code == 200 and r.json()["status"] == "cancelled"
        run = await get_run(client, docs, started["run_id"])
        assert run["status"] == "cancelled" and run["finished_at"]
        assert not app.state.run_manager.is_running(uuid.UUID(started["run_id"]))
    finally:
        api.run_research = original
        gate.set()


async def test_deleting_a_running_job_stops_it(client, app, docs):
    gate = asyncio.Event()

    async def hang(*a, **kw):
        await gate.wait()

    import app.api.agents as api

    original = api.run_research
    api.run_research = hang
    try:
        started = await start(client, docs)
        await asyncio.sleep(0)
        r = await client.delete(runs_url(docs, f"/{started['run_id']}"), headers=docs["headers"])
        assert r.status_code == 204 and not app.state.run_manager.is_running(
            uuid.UUID(started["run_id"])
        )
    finally:
        api.run_research = original
        gate.set()


async def test_jobs_started_by_someone_else_are_private(client, app, docs):
    member = await add_member(client, app, docs, "mia@example.com", Role.MEMBER)
    started = await start(client, docs)
    await finish(app, started["run_id"])
    r = await client.get(runs_url(member, f"/{started['run_id']}"), headers=member["headers"])
    assert r.status_code == 404


async def test_viewers_cannot_start_research(client, app, docs):
    viewer = await add_member(client, app, docs, "vic@example.com", Role.VIEWER)
    r = await client.post(
        f"/v1/workspaces/{docs['ws']}/research", json={"question": "x"}, headers=viewer["headers"]
    )
    assert r.status_code == 403


async def test_content_rules_apply_to_research(client, docs):
    await client.put(
        f"/v1/workspaces/{docs['ws']}/policy",
        json={"blocked_terms": ["zebra"]},
        headers=docs["headers"],
    )
    started = await start(client, docs, question="research the zebra")
    run = await get_run(client, docs, started["run_id"])
    for _ in range(50):
        if run["status"] != "running":
            break
        await asyncio.sleep(0.05)
        run = await get_run(client, docs, started["run_id"])
    assert run["result"]["refused"] is True


async def test_restarting_marks_interrupted_runs_failed(client, app, docs):
    from app.agents import runs

    run_id = await runs.create_run(
        app.state.sessionmaker,
        workspace_id=uuid.UUID(docs["ws"]),
        user_id=None,
        kind="research",
        question="x",
        options={},
    )
    assert await runs.interrupt_running(app.state.sessionmaker) == 1
    run = await get_run(client, docs, str(run_id))
    assert run["status"] == "failed" and "restart" in run["error"].lower()
