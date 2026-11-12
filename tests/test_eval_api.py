"""The evaluation API: golden sets, runs, and thumbs-down answers becoming tests."""

import json
import uuid

import pytest
from answer_helpers import add_doc, add_member
from eval_helpers import DOCS, RAW

from app.db.models import Role
from app.eval import golden

JSONL = "".join(json.dumps(r) + "\n" for r in RAW)


def base(space, suffix=""):
    return f"/v1/workspaces/{space['ws']}/eval{suffix}"


@pytest.fixture
async def docs(client, app, space):
    for name, text in DOCS.items():
        await add_doc(client, app, space, text, name)
    return space


async def make_set(client, space, name="tiny", jsonl=JSONL, expect=201):
    r = await client.post(
        base(space, "/sets"), json={"name": name, "jsonl": jsonl}, headers=space["headers"]
    )
    assert r.status_code == expect, r.text
    return r.json()


async def run_eval(client, app, space, set_id, expect=202, **body):
    r = await client.post(
        base(space, "/runs"), json={"set_id": set_id, **body}, headers=space["headers"]
    )
    assert r.status_code == expect, r.text
    if expect != 202:
        return r.json()
    await app.state.eval_manager.wait(uuid.UUID(r.json()["id"]))
    got = await client.get(base(space, f"/runs/{r.json()['id']}"), headers=space["headers"])
    return got.json()


# ---- golden sets ----------------------------------------------------------------------------


async def test_a_set_is_created_with_questions_and_counted(client, space):
    s = await make_set(client, space)
    assert (
        s["name"] == "tiny"
        and s["questions"] == 4
        and s["answerable"] == 3
        and s["unreviewed"] == 1
    )
    empty = await make_set(client, space, "empty", jsonl="")
    assert empty["questions"] == 0
    listed = (await client.get(base(space, "/sets"), headers=space["headers"])).json()
    assert [x["name"] for x in listed] == ["empty", "tiny"]


async def test_a_set_shows_its_questions(client, space):
    s = await make_set(client, space)
    got = (await client.get(base(space, f"/sets/{s['id']}"), headers=space["headers"])).json()
    assert [i["id"] for i in got["items"]] == ["a1", "a2", "a3", "u1"]
    a1 = got["items"][0]
    assert a1["evidence"] == [
        {"document": "billing", "contains": "request a refund within 30 days"}
    ]
    assert a1["smoke"] and a1["answerable"] and a1["source"] == "hand" and a1["reviewed"]
    assert got["items"][3]["answerable"] is False and got["items"][2]["reviewed"] is False


async def test_names_are_unique_and_bad_files_are_rejected_with_the_line(client, space):
    await make_set(client, space)
    dup = await make_set(client, space, expect=409)
    assert "already exists" in dup["detail"]
    bad = await make_set(client, space, "bad", jsonl='{"id": "x", "question": "ok?"}\n', expect=400)
    assert "line 1" in bad["detail"] and "evidence" in bad["detail"]
    r = await client.post(base(space, "/sets"), json={"name": ""}, headers=space["headers"])
    assert r.status_code == 422


async def test_a_set_is_renamed_and_deleted_with_its_questions(client, app, space):
    from sqlalchemy import func, select

    from app.db.models import GoldenItem

    s = await make_set(client, space)
    other = await make_set(client, space, "other", jsonl="")
    r = await client.patch(
        base(space, f"/sets/{s['id']}"), json={"description": "d"}, headers=space["headers"]
    )
    assert r.json()["description"] == "d" and r.json()["name"] == "tiny"
    clash = await client.patch(
        base(space, f"/sets/{s['id']}"), json={"name": "other"}, headers=space["headers"]
    )
    assert clash.status_code == 409 and other["name"] == "other"
    assert (
        await client.delete(base(space, f"/sets/{s['id']}"), headers=space["headers"])
    ).status_code == 204
    async with app.state.sessionmaker() as session:
        assert (
            await session.execute(select(func.count()).select_from(GoldenItem))
        ).scalar_one() == 0
    assert (
        await client.get(base(space, f"/sets/{s['id']}"), headers=space["headers"])
    ).status_code == 404


async def test_questions_are_added_edited_reviewed_and_deleted(client, space):
    s = await make_set(client, space, jsonl="")
    url = base(space, f"/sets/{s['id']}/items")
    item = {
        "id": "n1",
        "question": "How long is the invoice term?",
        "evidence": [{"document": "billing", "contains": "payable within 14 days"}],
        "reviewed": False,
    }
    created = await client.post(url, json=item, headers=space["headers"])
    assert created.status_code == 201 and created.json()["reviewed"] is False
    assert (await client.post(url, json=item, headers=space["headers"])).status_code == 409
    bad = await client.post(
        url, json={**item, "id": "n2", "evidence": []}, headers=space["headers"]
    )
    assert bad.status_code == 400 and "evidence" in bad.json()["detail"]
    signed = await client.patch(
        f"{url}/n1", json={"reviewed": True, "reference": "14 days."}, headers=space["headers"]
    )
    assert signed.json()["reviewed"] is True and signed.json()["reference"] == "14 days."
    assert signed.json()["evidence"][0]["document"] == "billing"  # untouched fields stay
    to_unanswerable = await client.patch(
        f"{url}/n1", json={"answerable": False}, headers=space["headers"]
    )
    assert to_unanswerable.status_code == 400  # it still has evidence
    assert (
        await client.patch(f"{url}/nope", json={"reviewed": True}, headers=space["headers"])
    ).status_code == 404
    assert (await client.delete(f"{url}/n1", headers=space["headers"])).status_code == 204
    assert (await client.delete(f"{url}/n1", headers=space["headers"])).status_code == 404


async def test_a_set_round_trips_through_export_and_import(client, space):
    s = await make_set(client, space)
    r = await client.get(base(space, f"/sets/{s['id']}/export"), headers=space["headers"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    assert 'filename="tiny.jsonl"' in r.headers["content-disposition"]
    assert golden.parse_lines(r.text) == golden.parse_lines(JSONL)
    copy = await make_set(client, space, "copy", jsonl="")
    imported = await client.post(
        base(space, f"/sets/{copy['id']}/import"), json={"jsonl": r.text}, headers=space["headers"]
    )
    assert imported.json()["questions"] == 4
    again = await client.post(
        base(space, f"/sets/{copy['id']}/import"), json={"jsonl": r.text}, headers=space["headers"]
    )
    assert again.status_code == 400 and "already has questions" in again.json()["detail"]
    replaced = await client.post(
        base(space, f"/sets/{copy['id']}/import"),
        json={"jsonl": r.text, "replace": True},
        headers=space["headers"],
    )
    assert replaced.json()["questions"] == 4


async def test_a_failed_import_leaves_the_set_as_it_was(client, space):
    s = await make_set(client, space)
    r = await client.post(
        base(space, f"/sets/{s['id']}/import"),
        json={"jsonl": "{broken", "replace": True},
        headers=space["headers"],
    )
    assert r.status_code == 400
    assert (await client.get(base(space, f"/sets/{s['id']}"), headers=space["headers"])).json()[
        "questions"
    ] == 4


async def test_viewers_read_but_members_write_and_other_workspaces_see_nothing(client, app, space):
    s = await make_set(client, space)
    viewer = await add_member(client, app, space, "vic@example.com", Role.VIEWER)
    assert (await client.get(base(viewer, "/sets"), headers=viewer["headers"])).status_code == 200
    assert (
        await client.get(base(viewer, f"/sets/{s['id']}/export"), headers=viewer["headers"])
    ).status_code == 200
    assert (
        await client.post(base(viewer, "/sets"), json={"name": "x"}, headers=viewer["headers"])
    ).status_code == 403
    assert (
        await client.delete(base(viewer, f"/sets/{s['id']}"), headers=viewer["headers"])
    ).status_code == 403
    member = await add_member(client, app, space, "mia@example.com", Role.MEMBER)
    assert (
        await client.post(base(member, "/sets"), json={"name": "mine"}, headers=member["headers"])
    ).status_code == 201
    other = (
        await client.post("/v1/workspaces", json={"name": "Other"}, headers=space["headers"])
    ).json()["id"]
    r = await client.get(f"/v1/workspaces/{other}/eval/sets/{s['id']}", headers=space["headers"])
    assert r.status_code == 404
    assert (
        await client.get(f"/v1/workspaces/{other}/eval/sets", headers=space["headers"])
    ).json() == []


# ---- runs -----------------------------------------------------------------------------------


async def test_a_run_evaluates_the_workspace_and_stores_its_report(client, app, docs):
    s = await make_set(client, docs)
    run = await run_eval(client, app, docs, s["id"])
    assert run["status"] == "completed" and run["progress"] == 100 and run["error"] is None
    assert run["suite"] == "tiny" and run["config_name"] == "default" and run["finished_at"]
    report = run["report"]
    assert report["counts"] == {
        "questions": 4,
        "answerable": 3,
        "unanswerable": 1,
        "answered": 3,
        "errors": 0,
    }
    assert report["metrics"]["mrr"] > 0 and report["metrics"]["abstention_rate"] == 1.0
    assert {i["id"] for i in report["items"]} == {"a1", "a2", "a3", "u1"}
    assert set(run["metrics"]) <= {
        "recall@5",
        "mrr",
        "faithfulness",
        "citation_recall",
        "abstention_rate",
    }
    assert report["meta"]["corpus"] == "1 collection(s) of the workspace" and report["meta"][
        "llm"
    ].startswith("fake")


async def test_a_run_can_use_a_custom_configuration_and_subset(client, app, docs):
    s = await make_set(client, docs)
    config = {
        "name": "dense-only",
        "retrieval": {"mode": "dense", "top_k": 3},
        "answer": {"enabled": False},
    }
    run = await run_eval(client, app, docs, s["id"], config=config, smoke=True)
    assert run["config_name"] == "dense-only" and run["report"]["counts"]["questions"] == 3
    assert "faithfulness" not in run["report"]["metrics"]
    assert run["config"]["options"]["smoke"] is True
    reviewed = await run_eval(client, app, docs, s["id"], reviewed_only=True)
    assert reviewed["report"]["counts"]["questions"] == 3


async def test_runs_are_listed_newest_first_and_can_be_filtered_by_set(client, app, docs):
    a, b = await make_set(client, docs, "a"), await make_set(client, docs, "b", jsonl="")
    r1 = await run_eval(client, app, docs, a["id"])
    r2 = await run_eval(client, app, docs, a["id"], smoke=True)
    listed = (await client.get(base(docs, "/runs"), headers=docs["headers"])).json()
    assert [r["id"] for r in listed] == [r2["id"], r1["id"]]
    assert (
        await client.get(base(docs, "/runs"), params={"set_id": b["id"]}, headers=docs["headers"])
    ).json() == []
    assert (
        await client.get(
            base(docs, "/runs"), params={"set_id": a["id"], "limit": 1}, headers=docs["headers"]
        )
    ).json()[0]["id"] == r2["id"]


async def test_a_run_report_is_available_as_markdown(client, app, docs):
    s = await make_set(client, docs)
    run = await run_eval(client, app, docs, s["id"])
    r = await client.get(base(docs, f"/runs/{run['id']}/report.md"), headers=docs["headers"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/markdown")
    assert (
        r.text.startswith("# Evaluation: tiny / default")
        and "## Retrieval" in r.text
        and "| recall |" in r.text
    )


async def test_two_runs_can_be_compared(client, app, docs):
    s = await make_set(client, docs)
    a = await run_eval(client, app, docs, s["id"])
    b = await run_eval(
        client,
        app,
        docs,
        s["id"],
        config={"name": "dense", "retrieval": {"mode": "dense", "top_k": 5}},
    )
    r = await client.get(
        base(docs, "/compare"), params={"base": a["id"], "head": b["id"]}, headers=docs["headers"]
    )
    assert r.status_code == 200
    body = r.json()
    assert body["base"]["config_name"] == "default" and body["head"]["config_name"] == "dense"
    assert {"metric", "base", "head", "change", "verdict"} <= set(body["deltas"][0])
    assert "mrr" in [d["metric"] for d in body["deltas"]]
    missing = await client.get(
        base(docs, "/compare"),
        params={"base": a["id"], "head": str(uuid.uuid4())},
        headers=docs["headers"],
    )
    assert missing.status_code == 404


async def test_a_run_of_an_unknown_set_is_not_found_and_records_nothing(client, space):
    ghost = await client.post(
        base(space, "/runs"), json={"set_id": str(uuid.uuid4())}, headers=space["headers"]
    )
    assert ghost.status_code == 404
    assert (await client.get(base(space, "/runs"), headers=space["headers"])).json() == []


async def test_a_run_rejects_settings_it_cannot_honour(client, docs):
    s = await make_set(client, docs)
    chunking = await run_eval(
        client,
        None,
        docs,
        s["id"],
        expect=400,
        config={"name": "x", "chunking": {"target_tokens": 100}},
    )
    assert "Chunking is fixed" in chunking["detail"]
    strategy = await run_eval(
        client, None, docs, s["id"], expect=400, config={"name": "x", "chunking_strategy": "fixed"}
    )
    assert "Chunking is fixed" in strategy["detail"]
    ghost = await run_eval(
        client, None, docs, s["id"], expect=404, collection_ids=[str(uuid.uuid4())]
    )
    assert "collections was not found" in ghost["detail"]
    empty = await make_set(client, docs, "empty", jsonl="")
    nothing = await run_eval(client, None, docs, empty["id"], expect=400)
    assert "no questions" in nothing["detail"]
    r = await client.post(
        base(docs, "/runs"),
        json={"set_id": s["id"], "config": {"name": "x", "ks": [3, 1]}},
        headers=docs["headers"],
    )
    assert r.status_code == 422


async def test_a_workspace_without_collections_cannot_be_evaluated(client, signup):
    headers = await signup("solo@example.com")
    ws = (await client.post("/v1/workspaces", json={"name": "Empty"}, headers=headers)).json()["id"]
    space = {"ws": ws, "headers": headers}
    s = await make_set(client, space)
    r = await run_eval(client, None, space, s["id"], expect=400)
    assert "no collections" in r["detail"]


async def test_an_evaluation_that_fails_is_recorded_as_failed(client, app, docs, monkeypatch):
    s = await make_set(client, docs)

    async def boom(*a, **kw):
        raise ValueError("the golden set is broken")

    monkeypatch.setattr("app.eval.service.evaluate", boom)
    run = await run_eval(client, app, docs, s["id"])
    assert (
        run["status"] == "failed"
        and run["error"] == "the golden set is broken"
        and run["finished_at"]
    )
    assert run["report"] is None


async def test_unexpected_errors_do_not_leak_details(client, app, docs, monkeypatch):
    s = await make_set(client, docs)

    async def boom(*a, **kw):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr("app.eval.service.evaluate", boom)
    run = await run_eval(client, app, docs, s["id"])
    assert (
        run["status"] == "failed"
        and "secret" not in run["error"]
        and run["error"] == "RuntimeError"
    )


async def test_runs_left_running_by_a_restart_are_marked_failed(client, app, docs):
    from app.eval import service

    s = await make_set(client, docs)
    done = await run_eval(client, app, docs, s["id"])
    async with app.state.sessionmaker() as session:
        from app.db.models import EvalRun, EvalStatus

        run = await session.get(EvalRun, uuid.UUID(done["id"]))
        run.status = EvalStatus.RUNNING
        await session.commit()
    assert await service.interrupt_running(app.state.sessionmaker) == 1
    got = (await client.get(base(docs, f"/runs/{done['id']}"), headers=docs["headers"])).json()
    assert got["status"] == "failed" and "restarted" in got["error"]


async def test_a_run_is_deleted_and_belongs_to_its_workspace(client, app, docs):
    s = await make_set(client, docs)
    run = await run_eval(client, app, docs, s["id"])
    other = (
        await client.post("/v1/workspaces", json={"name": "Other"}, headers=docs["headers"])
    ).json()["id"]
    assert (
        await client.get(f"/v1/workspaces/{other}/eval/runs/{run['id']}", headers=docs["headers"])
    ).status_code == 404
    viewer = await add_member(client, app, docs, "vic@example.com", Role.VIEWER)
    assert (
        await client.get(base(viewer, f"/runs/{run['id']}"), headers=viewer["headers"])
    ).status_code == 200
    assert (
        await client.delete(base(viewer, f"/runs/{run['id']}"), headers=viewer["headers"])
    ).status_code == 403
    assert (
        await client.delete(base(docs, f"/runs/{run['id']}"), headers=docs["headers"])
    ).status_code == 204
    assert (
        await client.get(base(docs, f"/runs/{run['id']}"), headers=docs["headers"])
    ).status_code == 404


async def test_deleting_the_set_keeps_its_runs(client, app, docs):
    s = await make_set(client, docs)
    run = await run_eval(client, app, docs, s["id"])
    await client.delete(base(docs, f"/sets/{s['id']}"), headers=docs["headers"])
    got = (await client.get(base(docs, f"/runs/{run['id']}"), headers=docs["headers"])).json()
    assert got["status"] == "completed" and got["suite"] == "tiny"


# ---- feedback becomes tests (6.9) -----------------------------------------------------------


def conv(space, suffix=""):
    return f"/v1/workspaces/{space['ws']}/conversations{suffix}"


async def thumbs_down(client, space, question="How long is the refund window?"):
    c = (await client.post(conv(space), json={}, headers=space["headers"])).json()["id"]
    said = await client.post(
        conv(space, f"/{c}/messages"), json={"content": question}, headers=space["headers"]
    )
    assert said.status_code == 200, said.text
    out = said.json()
    r = await client.post(
        conv(space, f"/{c}/messages/{out['message_id']}/feedback"),
        json={"value": -1},
        headers=space["headers"],
    )
    assert r.status_code == 200
    return c, out["message_id"]


async def test_thumbs_down_answers_are_listed_with_their_question(client, docs):
    _, message_id = await thumbs_down(client, docs)
    helpful = (await client.post(conv(docs), json={}, headers=docs["headers"])).json()["id"]
    ok = await client.post(
        conv(docs, f"/{helpful}/messages"),
        json={"content": "Where do orders ship from?"},
        headers=docs["headers"],
    )
    await client.post(
        conv(docs, f"/{helpful}/messages/{ok.json()['message_id']}/feedback"),
        json={"value": 1},
        headers=docs["headers"],
    )
    listed = (await client.get(base(docs, "/feedback"), headers=docs["headers"])).json()
    assert [f["message_id"] for f in listed] == [message_id]  # only the thumbs-down
    f = listed[0]
    assert f["question"] == "How long is the refund window?" and "30 days" in f["answer"]
    assert "billing" in f["cited_documents"] and f["promoted_to"] == [] and f["abstained"] is False


async def test_feedback_is_private_to_the_person_who_gave_it(client, app, docs):
    await thumbs_down(client, docs)
    member = await add_member(client, app, docs, "mia@example.com", Role.MEMBER)
    assert (await client.get(base(member, "/feedback"), headers=member["headers"])).json() == []
    s = await make_set(client, docs, jsonl="")
    mine = (await client.get(base(docs, "/feedback"), headers=docs["headers"])).json()[0]
    r = await client.post(
        base(member, f"/sets/{s['id']}/promote"),
        json={
            "message_id": mine["message_id"],
            "evidence": [{"document": "billing", "contains": "refund within 30 days"}],
        },
        headers=member["headers"],
    )
    assert r.status_code == 404  # not even an admin's or a colleague's feedback is reachable


async def test_a_thumbs_down_answer_becomes_an_unreviewed_golden_question(client, docs):
    _, message_id = await thumbs_down(client, docs)
    s = await make_set(client, docs, "regressions", jsonl="")
    r = await client.post(
        base(docs, f"/sets/{s['id']}/promote"),
        json={
            "message_id": message_id,
            "evidence": [{"document": "billing", "contains": "request a refund within 30 days"}],
            "reference": "Within 30 days.",
        },
        headers=docs["headers"],
    )
    assert r.status_code == 201, r.text
    item = r.json()
    assert (
        item["id"] == f"fb-{message_id[:8]}"
        and item["question"] == "How long is the refund window?"
    )
    assert item["source"] == "feedback" and item["reviewed"] is False and item["tag"] == "feedback"
    assert item["message_id"] == message_id and item["reference"] == "Within 30 days."
    listed = (await client.get(base(docs, "/feedback"), headers=docs["headers"])).json()
    assert listed[0]["promoted_to"] == ["regressions"]
    again = await client.post(
        base(docs, f"/sets/{s['id']}/promote"),
        json={
            "message_id": message_id,
            "id": "other-id",
            "evidence": [{"document": "billing", "contains": "x y"}],
        },
        headers=docs["headers"],
    )
    assert again.status_code == 409 and "already in this set" in again.json()["detail"]
    # a reviewer signs it off, and from then on it counts in reviewed-only runs
    signed = await client.patch(
        base(docs, f"/sets/{s['id']}/items/{item['id']}"),
        json={"reviewed": True},
        headers=docs["headers"],
    )
    assert signed.json()["reviewed"] is True and signed.json()["message_id"] == message_id


async def test_promoting_needs_evidence_unless_the_question_is_unanswerable(client, docs):
    _, message_id = await thumbs_down(client, docs)
    s = await make_set(client, docs, jsonl="")
    url = base(docs, f"/sets/{s['id']}/promote")
    no_evidence = await client.post(url, json={"message_id": message_id}, headers=docs["headers"])
    assert no_evidence.status_code == 400 and "evidence" in no_evidence.json()["detail"]
    unanswerable = await client.post(
        url,
        json={
            "message_id": message_id,
            "answerable": False,
            "evidence": [{"document": "x", "contains": "ignored"}],
        },
        headers=docs["headers"],
    )
    assert unanswerable.status_code == 201 and unanswerable.json()["answerable"] is False
    assert unanswerable.json()["evidence"] == []
    unknown = await client.post(
        url, json={"message_id": str(uuid.uuid4())}, headers=docs["headers"]
    )
    assert unknown.status_code == 404


async def test_only_thumbs_down_answers_can_be_promoted(client, docs):
    c = (await client.post(conv(docs), json={}, headers=docs["headers"])).json()["id"]
    said = await client.post(
        conv(docs, f"/{c}/messages"),
        json={"content": "Where do orders ship from?"},
        headers=docs["headers"],
    )
    s = await make_set(client, docs, jsonl="")
    r = await client.post(
        base(docs, f"/sets/{s['id']}/promote"),
        json={"message_id": said.json()["message_id"], "answerable": False},
        headers=docs["headers"],
    )
    assert r.status_code == 404
