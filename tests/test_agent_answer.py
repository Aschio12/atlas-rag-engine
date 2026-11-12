"""Answering with a strategy: the router, the agent loop, corrections, budgets, verification and
the run records they leave behind. The model is scripted, so every path is deterministic."""

import pytest
from agent_helpers import (
    Scripted,
    all_irrelevant,
    all_relevant,
    get_run,
    get_runs,
    plan,
    route,
    verdicts,
)
from answer_helpers import REFUNDS, SHIPPING, add_doc, ask, stream_answer, use_llm

REFUND_Q = "When are refunds issued?"
COMPARE_Q = "Compare refunds and shipping"


@pytest.fixture
async def docs(client, app, space):
    await add_doc(client, app, space)
    return space


def agent_info(out):
    return out["agent"]


async def test_the_simple_strategy_is_the_plain_pipeline_with_no_run_record(client, docs):
    out = await ask(client, docs, REFUND_Q, strategy="simple")
    assert (
        out["answer"].startswith("Refunds are issued")
        and out["agent"] is None
        and out["run_id"] is None
    )
    assert (await get_runs(client, docs))["total"] == 0


async def test_the_default_strategy_is_simple(client, docs):
    out = await ask(client, docs, REFUND_Q)
    assert out["agent"] is None and (await get_runs(client, docs))["total"] == 0


async def test_small_talk_gets_a_reply_without_searching(client, app, docs):
    llm = use_llm(app, Scripted())
    out = await ask(client, docs, "Hello!", strategy="auto")
    assert out["answer"] and out["sources"] == [] and out["abstained"] is False
    assert agent_info(out)["route"] == "chitchat" and agent_info(out)["strategy"] == "direct"
    assert out["confidence"]["level"] == "high" and llm.answer_calls() == []
    run = await get_run(client, docs, out["run_id"])
    assert run["status"] == "done" and run["route"] == "chitchat" and run["kind"] == "agent"
    assert [s["kind"] for s in run["steps"]] == ["route"]


async def test_a_plain_lookup_takes_the_simple_pipeline_but_is_recorded(client, app, docs):
    use_llm(app, Scripted(route=route("lookup")))
    out = await ask(client, docs, REFUND_Q, strategy="auto")
    assert out["answer"].startswith("Refunds are issued") and out["citations"]
    assert agent_info(out)["route"] == "lookup" and agent_info(out)["strategy"] == "simple"
    assert "plan" not in agent_info(out)  # no agent loop ran
    assert (await get_run(client, docs, out["run_id"]))["status"] == "done"


async def test_a_comparison_goes_to_the_agent_which_searches_each_part(client, app, docs):
    llm = use_llm(app, Scripted(route=route("comparison", subs=["refunds", "shipping"])))
    out = await ask(client, docs, COMPARE_Q, strategy="auto")
    info = agent_info(out)
    assert info["route"] == "comparison" and info["strategy"] == "agent"
    assert [p["question"] for p in info["plan"]] == ["refunds", "shipping"]
    run = await get_run(client, docs, out["run_id"])
    kinds = [s["kind"] for s in run["steps"]]
    assert (
        kinds[:2] == ["route", "plan"]
        and kinds.count("search") == 2
        and kinds[-2:] == ["answer", "verify"]
    )
    assert [s["seq"] for s in run["steps"]] == list(range(1, len(kinds) + 1))
    assert llm.count("route") == 1 and out["agent"]["budget"]["tool_calls"] == 2


async def test_without_a_model_answer_the_rules_still_route_and_plan(client, docs):
    out = await ask(client, docs, COMPARE_Q, strategy="auto")  # the fake model gives no JSON
    assert agent_info(out)["route"] == "comparison" and agent_info(out)["strategy"] == "agent"
    assert [p["question"] for p in agent_info(out)["plan"]] == ["refunds", "shipping"]
    assert out["citations"]


async def test_a_passage_found_for_one_part_counts_for_the_next(client, docs):
    out = await ask(client, docs, COMPARE_Q, strategy="agent")
    steps = (await get_run(client, docs, out["run_id"]))["steps"]
    kinds = [s["kind"] for s in steps]
    assert "rewrite" not in kinds and kinds.count("search") == 2  # no pointless retries
    grade = [s for s in steps if s["kind"] == "grade"][1]
    assert "already collected" in grade["summary"]


async def test_off_topic_questions_are_declined_politely(client, app, docs):
    llm = use_llm(app, Scripted(route=route("out_of_scope", 0.97)))
    out = await ask(client, docs, "What is the capital of France?", strategy="auto")
    assert out["refused"] is True and out["sources"] == [] and "documents" in out["answer"]
    assert agent_info(out)["route"] == "out_of_scope" and llm.answer_calls() == []


async def test_an_unsure_off_topic_guess_is_searched_to_be_safe(client, app, docs):
    use_llm(app, Scripted(route=route("out_of_scope", 0.6)))
    out = await ask(client, docs, REFUND_Q, strategy="auto")
    assert out["refused"] is False and agent_info(out)["route"] == "lookup" and out["citations"]


async def test_the_agent_strategy_always_runs_the_loop_and_reports_it(client, app, docs):
    use_llm(app, Scripted(plan=plan(REFUND_Q), grade=all_relevant, verify=verdicts("supported")))
    out = await ask(client, docs, REFUND_Q, strategy="agent")
    info = agent_info(out)
    assert info["strategy"] == "agent" and info["iterations"] == 1 and info["regenerated"] is False
    assert info["stopped_early"] is None and info["budget"]["exhausted"] == []
    assert out["citations"] and out["sources"][0]["title"] == "handbook"
    assert out["retrieval_trace"]["retrievals"]  # the searches the agent ran, for the trace


async def test_poor_results_are_retried_differently_then_the_agent_gives_up(client, app, docs):
    llm = use_llm(app, Scripted(plan=plan("zebra migration patterns"), grade=all_irrelevant))
    out = await ask(client, docs, "zebra migration patterns", strategy="agent")
    run = await get_run(client, docs, out["run_id"])
    kinds = [s["kind"] for s in run["steps"]]
    assert (
        kinds.count("search") == 2 and kinds.count("rewrite") == 2
    )  # one retry, then no new angle
    assert out["abstained"] is True and out["sources"] == [] and llm.count("grade") == 2
    steps = run["steps"]
    assert "No different query left" in [x for x in steps if x["kind"] == "rewrite"][-1]["summary"]
    queries = [x["input"]["query"] for x in steps if x["kind"] == "search"]
    assert len({q.casefold() for q in queries}) == 2  # never the same query twice


async def test_corrections_can_be_switched_off(client, app, docs):
    use_llm(app, Scripted(plan=plan("zebra migration"), grade=all_irrelevant))
    out = await ask(client, docs, "zebra migration", strategy="agent", agent={"corrective": False})
    kinds = [s["kind"] for s in (await get_run(client, docs, out["run_id"]))["steps"]]
    assert kinds.count("search") == 1 and "rewrite" not in kinds


async def test_a_rewrite_that_finds_the_answer_ends_the_correcting(client, app, docs):
    calls = []

    def grade(prompt):
        calls.append(prompt)
        relevant = len(calls) > 1  # the first search is judged useless, the second useful
        return {"grades": [{"id": 1, "relevant": relevant, "score": 0.9 if relevant else 0.1}]}

    use_llm(
        app,
        Scripted(plan=plan(REFUND_Q), grade=grade, rewrite={"query": "refund window purchase"}),
    )
    out = await ask(client, docs, REFUND_Q, strategy="agent")
    run = await get_run(client, docs, out["run_id"])
    kinds = [s["kind"] for s in run["steps"]]
    assert kinds.count("rewrite") == 1 and kinds.count("search") == 2
    rewrite = next(s for s in run["steps"] if s["kind"] == "rewrite")
    assert "refund window purchase" in rewrite["summary"]
    assert out["abstained"] is False and out["citations"]


async def test_a_second_correction_widens_to_every_collection(client, app, docs):
    other = (
        await client.post(
            f"/v1/workspaces/{docs['ws']}/collections",
            json={"name": "other"},
            headers=docs["headers"],
        )
    ).json()["id"]
    use_llm(app, Scripted(plan=plan("zebra migration"), grade=all_irrelevant))
    out = await ask(
        client,
        docs,
        "zebra migration",
        strategy="agent",
        collection_ids=[docs["url"].split("/collections/")[1].split("/")[0]],
    )
    kinds = [s["kind"] for s in (await get_run(client, docs, out["run_id"]))["steps"]]
    assert "widen" in kinds
    assert other  # the widened search is allowed to look anywhere the user may read


async def test_the_budget_ends_a_run_gracefully_and_the_answer_says_so(client, app, docs):
    use_llm(app, Scripted(plan=plan(REFUND_Q, "shipping"), grade=all_irrelevant))
    out = await ask(client, docs, REFUND_Q, strategy="agent", agent={"max_llm_calls": 2})
    info = agent_info(out)
    assert "model call" in info["budget"]["exhausted"]
    assert any("model call limit" in w for w in out["warnings"])
    assert info["budget"]["llm_calls"] <= 4  # the limit, plus the final answer and its check
    assert out["answer"]  # it still answered, from what it had


async def test_a_tool_call_limit_stops_the_searching(client, app, docs):
    use_llm(app, Scripted(plan=plan("one thing", "another thing", "a third thing")))
    out = await ask(client, docs, "x", strategy="agent", agent={"max_tool_calls": 1})
    searches = [
        s for s in (await get_run(client, docs, out["run_id"]))["steps"] if s["kind"] == "search"
    ]
    assert len(searches) == 1 and "tool call" in agent_info(out)["budget"]["exhausted"]


async def test_the_time_limit_stops_a_slow_run(client, app, docs, monkeypatch):
    import itertools
    import time
    import types

    import app.agents.budget as budget

    ticks = itertools.count(1)  # every look at the clock is 100 s later than the last
    clock = types.SimpleNamespace(
        monotonic=lambda: time.monotonic() + 100 * next(ticks), perf_counter=time.perf_counter
    )
    monkeypatch.setattr(budget, "time", clock)
    use_llm(app, Scripted(plan=plan(REFUND_Q, "shipping")))
    out = await ask(client, docs, REFUND_Q, strategy="agent", agent={"timeout_s": 5})
    assert "time" in agent_info(out)["budget"]["exhausted"] and out["answer"]


async def test_an_answer_with_an_unsupported_claim_is_rewritten_once(client, app, docs):
    llm = use_llm(
        app,
        Scripted(
            plan=plan(REFUND_Q),
            grade=all_relevant,
            verify=(verdicts("contradicted"), verdicts("supported")),
        ),
    )
    out = await ask(client, docs, REFUND_Q, strategy="agent")
    assert agent_info(out)["regenerated"] is True and llm.count("verify") == 2
    first, second = llm.answer_calls()[:2]
    assert (
        "contradicts the sources" in second[-1].content and "contradicts" not in first[-1].content
    )
    kinds = [s["kind"] for s in (await get_run(client, docs, out["run_id"]))["steps"]]
    assert kinds[-4:] == ["answer", "verify", "answer", "verify"]


async def test_regeneration_happens_at_most_as_often_as_allowed(client, app, docs):
    llm = use_llm(
        app, Scripted(plan=plan(REFUND_Q), grade=all_relevant, verify=verdicts("unsupported"))
    )
    out = await ask(client, docs, REFUND_Q, strategy="agent", agent={"max_regenerations": 0})
    assert agent_info(out)["regenerated"] is False and llm.count("verify") == 1
    assert any("could not be verified" in w for w in out["warnings"])


async def test_verification_can_be_switched_off(client, app, docs):
    llm = use_llm(app, Scripted(plan=plan(REFUND_Q), grade=all_relevant))
    await ask(client, docs, REFUND_Q, strategy="agent", agent={"verify": False})
    assert llm.count("verify") == 0


async def test_the_agent_streams_its_steps_before_the_answer(client, docs):
    events, _ = await stream_answer(client, docs, COMPARE_Q, strategy="agent")
    names = [n for n, _ in events]
    assert names[-1] == "done" and names.count("done") == 1
    assert names.index("step") < names.index("retrieval") < names.index("token")
    steps = [d for n, d in events if n == "step"]
    assert [s["seq"] for s in steps] == list(range(1, len(steps) + 1))
    done = events[-1][1]
    assert done["agent"]["strategy"] == "agent" and done["run_id"]
    assert "".join(d["text"] for n, d in events if n == "token") == done["answer"]


async def test_small_talk_streams_too(client, docs):
    events, _ = await stream_answer(client, docs, "Thanks!", strategy="auto")
    names = [n for n, _ in events]
    assert names[0] == "step" and "token" in names and names[-1] == "done"


async def test_a_model_outage_ends_the_run_as_failed_with_an_error_event(client, app, docs):
    from app.providers.errors import ProviderError

    def down(_prompt):
        raise ProviderError("llm", "HTTP 503")

    use_llm(app, Scripted(route=route("chitchat"), chitchat=down))
    r = await client.post(
        f"/v1/workspaces/{docs['ws']}/answer",
        json={"question": "Tell me something fun about cats", "strategy": "auto"},
        headers=docs["headers"],
    )
    assert r.status_code == 502
    run = (await get_runs(client, docs))["items"][0]
    assert run["status"] == "failed" and run["error"]


async def test_the_workspace_policy_still_applies_to_the_agent(client, app, docs):
    await client.put(
        f"/v1/workspaces/{docs['ws']}/policy",
        json={"blocked_terms": ["zebra"], "disclaimer": "Not legal advice."},
        headers=docs["headers"],
    )
    blocked = await ask(client, docs, "tell me about the zebra", strategy="agent")
    assert blocked["refused"] is True and (await get_runs(client, docs))["total"] == 0
    out = await ask(client, docs, REFUND_Q, strategy="agent")
    assert out["answer"].endswith("Not legal advice.")


async def test_refunds_and_shipping_text_is_what_the_fake_documents_contain():
    assert "14 days" in REFUNDS and "Rotterdam" in SHIPPING  # the corpus the tests above rely on


# ---- tools ----------------------------------------------------------------------------------

SALES = "region,amount\nnorth,100\nsouth,250\nnorth,50\n"


async def set_tools(client, space, tools):
    r = await client.put(
        f"/v1/workspaces/{space['ws']}/policy",
        json={"allowed_tools": tools},
        headers=space["headers"],
    )
    assert r.status_code == 200, r.text


async def test_a_workspace_can_take_tools_away_from_the_agent(client, app, docs):
    await set_tools(client, docs, ["calculator"])
    use_llm(app, Scripted(plan=plan(REFUND_Q)))
    out = await ask(client, docs, REFUND_Q, strategy="agent")
    assert agent_info(out)["tools"] == ["calculator"]
    search = next(
        s for s in (await get_run(client, docs, out["run_id"]))["steps"] if s["kind"] == "search"
    )
    assert "not permitted" in search["summary"] and out["abstained"] is True


async def test_a_request_can_narrow_the_tools_but_not_widen_them(client, app, docs):
    await set_tools(client, docs, ["search_collection", "calculator"])
    use_llm(app, Scripted(plan=plan(REFUND_Q)))
    wide = await ask(
        client, docs, REFUND_Q, strategy="agent", agent={"tools": ["calculator", "web_search"]}
    )
    assert agent_info(wide)["tools"] == ["calculator"]  # web_search is not in the workspace's list
    narrow = await ask(
        client, docs, REFUND_Q, strategy="agent", agent={"tools": ["search_collection"]}
    )
    assert agent_info(narrow)["tools"] == ["search_collection"]


async def test_an_aggregation_question_is_answered_from_a_table_with_sql(client, app, space):
    await add_doc(client, app, space, SALES, "sales.csv", content_type="text/csv")
    llm = use_llm(
        app,
        Scripted(
            route=route("aggregation"),
            sql={
                "sql": "SELECT region, SUM(amount) AS total FROM sales "
                "GROUP BY region ORDER BY region"
            },
        ),
    )
    out = await ask(client, space, "What is the total amount per region?", strategy="auto")
    run = await get_run(client, space, out["run_id"])
    sql = next(s for s in run["steps"] if s["kind"] == "sql")
    assert "2 row(s)" in sql["summary"] and llm.count("sql") == 1
    answer_prompt = llm.answer_calls()[-1][-1].content
    assert "north" in answer_prompt and "150" in answer_prompt and "250" in answer_prompt


async def test_a_bad_sql_query_is_retried_with_the_error_then_abandoned(client, app, space):
    await add_doc(client, app, space, SALES, "sales.csv", content_type="text/csv")
    llm = use_llm(app, Scripted(route=route("aggregation"), sql={"sql": "DROP TABLE sales"}))
    out = await ask(client, space, "What is the total amount per region?", strategy="auto")
    assert llm.count("sql") == 2  # the second prompt carries the error
    assert (
        "only SELECT"
        in llm.calls[[k for k in range(len(llm.kinds)) if llm.kinds[k] == "sql"][1]][0].content
    )
    run = await get_run(client, space, out["run_id"])
    assert any("Could not produce a working SQL query" in s["summary"] for s in run["steps"])


# ---- conversations --------------------------------------------------------------------------


async def test_a_conversation_message_can_use_the_agent_and_keeps_its_record(client, docs):
    base = f"/v1/workspaces/{docs['ws']}/conversations"
    cid = (await client.post(base, json={}, headers=docs["headers"])).json()["id"]
    r = await client.post(
        f"{base}/{cid}/messages",
        json={"content": COMPARE_Q, "strategy": "agent"},
        headers=docs["headers"],
    )
    assert r.status_code == 200, r.text
    answer = r.json()["answer"]
    assert answer["agent"]["strategy"] == "agent" and answer["run_id"]
    saved = (await client.get(f"{base}/{cid}", headers=docs["headers"])).json()["messages"][1]
    assert (
        saved["metadata"]["agent"]["route"] == "multi_hop"
        and saved["metadata"]["run_id"] == answer["run_id"]
    )
    assert (await get_run(client, docs, answer["run_id"]))["question"] == COMPARE_Q
