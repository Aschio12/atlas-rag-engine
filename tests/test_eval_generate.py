"""Drafting golden questions with a model: only checkable quotes survive."""

import json

import pytest
from answer_helpers import SpyLLM
from eval_helpers import DOCS, config

from app.eval.generate import generate_items, sample_passages
from app.eval.scratch import scratch_env
from app.providers.errors import ProviderError

REFUND = "You can request a refund within 30 days of a charge"
SHIP = "Orders ship from the warehouse in Rotterdam within two business days"


@pytest.fixture
def corpus(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    for name, text in DOCS.items():
        (folder / name).write_text(text)
    return folder


def draft(question="How long is the refund window?", reference="30 days.", quotes=None):
    return json.dumps(
        {
            "question": question,
            "reference": reference,
            "quotes": quotes if quotes is not None else [{"passage": 1, "sentence": REFUND}],
        }
    )


class Drafter(SpyLLM):
    """Returns a draft whose quote is taken from whichever passage was shown."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def _text(self, messages):
        return self.fn(messages[-1].content)


async def generate(corpus, llm, **kw):
    cfg = config()
    async with scratch_env(corpus, cfg) as env:
        env.providers._llm = llm
        return await generate_items(env, **kw)


def first_sentence(prompt):
    body = prompt.split('<passage number="1"', 1)[1].split(">\n", 1)[1].split("</passage>")[0]
    return body.strip().split(". ")[0].split("\n")[-1].strip().rstrip(".")


async def test_questions_are_drafted_from_passages_and_start_unreviewed(corpus):
    def reply(prompt):
        return draft(quotes=[{"passage": 1, "sentence": first_sentence(prompt)}])

    items, rejected = await generate(corpus, Drafter(reply), count=2)
    assert len(items) + rejected == 2 and items
    for item in items:
        assert item.source == "generated" and item.reviewed is False and item.answerable
        assert item.tag == "generated" and item.reference == "30 days." and item.id.startswith("g")
        assert item.evidence[0].document in {"billing", "shipping"}


async def test_a_quote_that_is_not_in_the_passage_discards_the_draft(corpus):
    llm = Drafter(
        lambda p: draft(quotes=[{"passage": 1, "sentence": "Refunds take ninety days, always."}])
    )
    items, rejected = await generate(corpus, llm, count=2)
    assert items == [] and rejected == 2  # made-up evidence never enters a golden set


@pytest.mark.parametrize(
    "bad",
    [
        "not json at all",
        json.dumps({"question": "x?", "quotes": []}),
        json.dumps({"question": "A fine long question?", "quotes": "nope"}),
        json.dumps(
            {"question": "A fine long question?", "quotes": [{"passage": 9, "sentence": REFUND}]}
        ),
        json.dumps({"question": "A fine long question?", "quotes": [{"sentence": REFUND}]}),
        json.dumps(
            {"question": "A fine long question?", "quotes": [{"passage": 1, "sentence": "short"}]}
        ),
    ],
)
async def test_unusable_drafts_are_rejected(corpus, bad):
    items, rejected = await generate(corpus, Drafter(lambda p: bad), count=1)
    assert items == [] and rejected == 1


async def test_a_question_that_gives_its_answer_away_is_rejected(corpus):
    def reply(prompt):
        sentence = first_sentence(prompt)
        return draft(question=sentence + "?", quotes=[{"passage": 1, "sentence": sentence}])

    items, rejected = await generate(corpus, Drafter(reply), count=1)
    assert items == [] and rejected == 1


async def test_a_model_outage_just_rejects_the_draft(corpus):
    class Down(SpyLLM):
        async def complete(self, messages, **kw):
            raise ProviderError("llm", "HTTP 503")

    items, rejected = await generate(corpus, Down(), count=1)
    assert items == [] and rejected == 1


async def test_two_passage_questions_need_both_quotes_from_different_documents(corpus):
    import re

    quotes = {"billing": REFUND, "shipping": SHIP}

    def reply(prompt):
        assert "two passages from different documents" in prompt
        shown = re.findall(r'<passage number="(\d)" document="(\w+)"', prompt)
        return draft(
            question="How long is the refund window and where do orders ship from?",
            quotes=[{"passage": int(n), "sentence": quotes[doc]} for n, doc in shown],
        )

    cfg = config()
    async with scratch_env(corpus, cfg) as env:
        env.providers._llm = Drafter(reply)
        items, rejected = await generate_items(env, 0, multi=1)
    assert rejected == 0 and len(items) == 1
    (item,) = items
    assert item.tag == "multi" and {e.document for e in item.evidence} == {"billing", "shipping"}
    assert item.source == "generated" and not item.reviewed


async def test_the_same_seed_picks_the_same_passages_and_a_small_corpus_runs_out(corpus):
    cfg = config()
    async with scratch_env(corpus, cfg) as env:
        a = await sample_passages(env, seed=1)
        b = await sample_passages(env, seed=1)
        c = await sample_passages(env, seed=2)
        assert a == b and sorted(p.text for p in a) == sorted(p.text for p in c)
        env.providers._llm = Drafter(lambda p: "no")
        items, rejected = await generate_items(env, 500)
        assert items == [] and rejected == len(a)  # asked for 500, only so many passages exist
