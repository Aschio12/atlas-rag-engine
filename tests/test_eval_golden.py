"""Golden sets: the file format, its validation, and the committed Kestrel suite."""

import json
from pathlib import Path

import pytest

from app.eval import golden
from app.eval.golden import EvalItem, parse_item, parse_lines
from app.eval.suite import load_suite
from app.retrieve.bench import Evidence

SUITE = Path(__file__).resolve().parents[1] / "benchmarks" / "suites" / "kestrel-docs"


def good(**over):
    base = {
        "id": "q1",
        "question": "How long is the refund window?",
        "evidence": [{"document": "billing", "contains": "refund within 30 days"}],
    }
    return {**base, **over}


def test_a_minimal_question_gets_sensible_defaults():
    item = parse_item(good())
    assert item.answerable and item.reviewed and item.source == "hand" and not item.smoke
    assert item.reference == "" and item.reference_text == "refund within 30 days"
    assert item.evidence == (Evidence("billing", "refund within 30 days"),)


def test_every_field_round_trips_through_json():
    item = parse_item(
        good(
            tag="paraphrase", reference=" Within 30 days. ", source="generated",
            reviewed=False, smoke=True,
        )
    )  # fmt: skip
    again = parse_item(json.loads(json.dumps(item.to_dict())))
    assert again == item and again.reference == "Within 30 days."  # whitespace is tidied


def test_unanswerable_questions_have_no_evidence_and_say_so_in_the_file():
    item = parse_item({"id": "u1", "question": "Is there a Mars region?", "answerable": False})
    assert not item.answerable and item.evidence == ()
    assert item.to_dict()["answerable"] is False and item.to_dict()["evidence"] == []


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not an object", "JSON object"),
        (good(id=""), "id must be"),
        (good(id="has space"), "id must be"),
        (good(id="x" * 65), "id must be"),
        (good(question=" "), "question is required"),
        (good(question="hi"), "too short"),
        (good(question="q" * 1001), "longer than"),
        (good(evidence=[]), "needs at least one evidence"),
        (good(evidence="x"), "list of at most"),
        (good(evidence=[{"document": "a", "contains": "b"}] * 9), "list of at most"),
        (good(evidence=["x"]), "document and a phrase"),
        (good(evidence=[{"document": "billing"}]), "contains is required"),
        (good(evidence=[{"document": "", "contains": "x"}]), "document is required"),
        (good(answerable=False), "no evidence"),
        (good(answerable="no"), "true or false"),
        (good(source="oracle"), "source must be"),
        (good(reviewed="yes"), "true or false"),
        (good(smoke=1), "true or false"),
        (good(reference=5), "must be text"),
        (good(tag="t" * 41), "longer than"),
    ],
)
def test_bad_questions_are_rejected_with_the_reason(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_item(raw)


def test_a_file_reports_the_line_of_a_mistake_and_duplicate_ids():
    text = json.dumps(good()) + "\n\n" + json.dumps(good(id="q2", question="?")) + "\n"
    with pytest.raises(ValueError, match="golden set line 3: question is too short"):
        parse_lines(text)
    with pytest.raises(ValueError, match="line 1: "):
        parse_lines("{not json\n")
    with pytest.raises(ValueError, match="'q1' appears more than once"):
        parse_lines(json.dumps(good()) + "\n" + json.dumps(good()) + "\n")
    assert [i.id for i in parse_lines(json.dumps(good()) + "\n\n")] == ["q1"]


def test_dump_and_parse_are_inverse():
    items = [parse_item(good()), parse_item(good(id="u1", answerable=False, evidence=[]))]
    assert parse_lines(golden.dump_lines(items)) == items


def test_selecting_questions_for_a_run():
    items = [
        EvalItem("a", "question a?", (Evidence("d", "p"),), smoke=True),
        EvalItem("b", "question b?", (Evidence("d", "p"),), reviewed=False),
        EvalItem("c", "question c?", (Evidence("d", "p"),), smoke=True, reviewed=False),
    ]
    assert [i.id for i in golden.select(items)] == ["a", "b", "c"]
    assert [i.id for i in golden.select(items, smoke=True)] == ["a", "c"]
    assert [i.id for i in golden.select(items, reviewed_only=True)] == ["a"]
    assert [i.id for i in golden.select(items, smoke=True, reviewed_only=True)] == ["a"]
    with pytest.raises(ValueError, match="no questions are left"):
        golden.select(items[1:2], smoke=True)


def test_evidence_is_checked_against_the_corpus(tmp_path):
    (tmp_path / "billing.md").write_text(
        "# Billing\n\nYou can request a refund   within 30 days.\n"
    )
    ok = parse_item(good(evidence=[{"document": "Billing", "contains": "REFUND within 30 days"}]))
    wrong_phrase = parse_item(
        good(id="q2", evidence=[{"document": "billing", "contains": "60 days"}])
    )
    wrong_doc = parse_item(good(id="q3", evidence=[{"document": "shipping", "contains": "x y"}]))
    problems = golden.check_against_corpus([ok, wrong_phrase, wrong_doc], tmp_path)
    assert problems == [
        "q2: 'billing' does not contain '60 days'",
        "q3: no document named 'shipping'",
    ]


def test_the_summary_counts_what_a_report_needs():
    items = [
        parse_item(good(tag="a", smoke=True)),
        parse_item(good(id="q2", tag="a", source="generated", reviewed=False)),
        parse_item({"id": "u", "question": "Is it so?", "answerable": False, "tag": "near-miss"}),
    ]
    s = golden.summarise(items)
    assert s["questions"] == 3 and s["answerable"] == 2 and s["unanswerable"] == 1
    assert s["unreviewed"] == 1 and s["smoke"] == 1
    assert s["by_tag"] == {"a": 2, "near-miss": 1}
    assert s["by_source"] == {"hand": 2, "generated": 1, "feedback": 0}


# ---- the committed suite --------------------------------------------------------------------


def test_the_kestrel_suite_is_consistent_with_its_corpus():
    suite = load_suite(SUITE)
    assert suite.problems() == []  # every evidence phrase is really in the document it names
    assert suite.name == "kestrel-docs" and suite.corpus.name == "corpus"


def test_the_kestrel_suite_has_the_questions_the_plan_asks_for():
    items = load_suite(SUITE).items
    s = golden.summarise(items)
    assert 60 <= s["questions"] <= 100
    assert (
        s["unanswerable"] >= 10 and s["by_tag"]["near-miss"] >= 5
    )  # hard negatives, not just trivia
    multi = [i for i in items if i.tag == "multi"]
    assert len(multi) >= 10 and sum(len(i.evidence) >= 2 for i in multi) >= 10
    assert {"keyword", "paraphrase", "multi", "near-miss", "unanswerable"} <= set(s["by_tag"])
    assert 15 <= s["smoke"] <= 30
    smoke = [i for i in items if i.smoke]
    assert any(not i.answerable for i in smoke) and any(i.tag == "multi" for i in smoke)
    assert all(i.reference for i in items if i.answerable)  # a reference answer for every one


def test_a_suite_needs_a_manifest_a_corpus_and_a_golden_file(tmp_path):
    with pytest.raises(ValueError, match="no suite.yaml"):
        load_suite(tmp_path)
    (tmp_path / "suite.yaml").write_text("name: x\n")
    with pytest.raises(ValueError, match="needs a name, a corpus folder and a golden file"):
        load_suite(tmp_path)
    (tmp_path / "suite.yaml").write_text("name: x\ncorpus: nowhere\ngolden: g.jsonl\n")
    with pytest.raises(ValueError, match="does not exist"):
        load_suite(tmp_path)
    (tmp_path / "suite.yaml").write_text("name: [unclosed")
    with pytest.raises(ValueError, match="not valid YAML"):
        load_suite(tmp_path)
