"""A tiny corpus, golden set and suite for the evaluation tests (a second to index, not ten)."""

import json
from pathlib import Path

from answer_helpers import SpyLLM

from app.eval.config import EvalConfig, parse_config
from app.eval.golden import EvalItem, parse_item

DOCS = {
    "billing.md": (
        "# Billing\n\n## Refunds\n\nYou can request a refund within 30 days of a charge, provided "
        "the charge was a plan fee. Approved refunds are returned to the original payment "
        "method.\n\n"
        "## Invoices\n\nInvoices are issued on the first day of each month and are payable "
        "within 14 days by card or bank transfer.\n"
    ),
    "shipping.md": (
        "# Shipping\n\n## Delivery\n\nOrders ship from the warehouse in Rotterdam within two "
        "business days. Express delivery arrives the next morning.\n\n## Returns\n\nReturn "
        "parcels must be sent back within 14 days using the prepaid label.\n"
    ),
}
RAW = [
    {
        "id": "a1", "tag": "paraphrase", "smoke": True,
        "question": "How long do I have to request a refund?",
        "evidence": [{"document": "billing", "contains": "request a refund within 30 days"}],
        "reference": "You can request a refund within 30 days of a charge.",
    },
    {
        "id": "a2", "tag": "keyword", "smoke": True,
        "question": "Where do orders ship from, Rotterdam?",
        "evidence": [{"document": "shipping", "contains": "ship from the warehouse in Rotterdam"}],
        "reference": "Orders ship from the warehouse in Rotterdam.",
    },
    {
        "id": "a3", "tag": "multi", "reviewed": False,
        "question": "How long is the refund window and how fast do orders ship?",
        "evidence": [
            {"document": "billing", "contains": "request a refund within 30 days"},
            {"document": "shipping", "contains": "within two business days"},
        ],
    },
    {"id": "u1", "tag": "unanswerable", "smoke": True, "answerable": False, "evidence": [],
     "question": "What is the capital of France?"},
]  # fmt: skip


def items() -> list[EvalItem]:
    return [parse_item(r) for r in RAW]


def config(**over) -> EvalConfig:
    base = {
        "name": "test",
        "chunking": {"target_tokens": 64, "overlap_tokens": 8, "max_tokens": 128},
        "retrieval": {"mode": "hybrid", "top_k": 5, "rerank": {"enabled": True}},
        "answer": {"strategy": "simple"},
    }
    return EvalConfig.model_validate({**base, **over})


def write_suite(root: Path, raw=RAW) -> Path:
    corpus = root / "corpus"
    corpus.mkdir(parents=True)
    for name, text in DOCS.items():
        (corpus / name).write_text(text)
    (root / "golden.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    (root / "suite.yaml").write_text(
        "name: tiny\ndescription: two pages\ncorpus: corpus\ngolden: golden.jsonl\n"
    )
    return root


CONFIG_YAML = """\
name: tiny-hybrid
chunking: {target_tokens: 64, overlap_tokens: 8, max_tokens: 128}
retrieval: {mode: hybrid, top_k: 5, rerank: {enabled: true}}
answer: {strategy: simple}
"""


def write_config(path: Path, text: str = CONFIG_YAML) -> Path:
    path.write_text(text)
    assert parse_config(text)
    return path


class Judging(SpyLLM):
    """Answers like the fake model, except that it gives scripted faithfulness verdicts."""

    def __init__(self, verdict="supported"):
        super().__init__()
        self.verdict = verdict

    def _text(self, messages):
        prompt = messages[-1].content
        if "You judge whether an answer is faithful" in prompt:
            n = prompt.count("\n1. ") + prompt.count("\n2. ") + prompt.count("\n3. ")
            return json.dumps(
                {"verdicts": [{"id": i, "verdict": self.verdict} for i in range(1, max(n, 1) + 1)]}
            )
        return super()._text(messages)
