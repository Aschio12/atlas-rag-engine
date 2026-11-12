"""What an answer cost (Phase 6.8), from prices the operator configures.

Atlas does not know what any model costs: prices change, differ by contract and by region, and a
number that was right when it was typed becomes a wrong number in a dashboard. So prices come from
`MODEL_PRICES` and a model without one has an *unknown* cost, reported as such (`known: false`)
and left out of totals, never as zero. A local model that really is free can be priced at 0
explicitly.

    MODEL_PRICES='{"my-model": {"input_per_1m": 1.0, "output_per_1m": 4.0,
                                "cached_input_per_1m": 0.1}}'

Lookup tries `provider:model`, then `model`, then `provider:*`.
"""

from __future__ import annotations

from typing import Any

PER = 1_000_000


def find_price(
    prices: dict[str, dict[str, float]], provider: str, model: str
) -> dict[str, float] | None:
    for key in (f"{provider}:{model}", model, f"{provider}:*"):
        if key in prices:
            return prices[key]
    return None


def cost_of(
    prices: dict[str, dict[str, float]],
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    """The cost of one answer's tokens: {currency, known, input, output, total, model}.

    `cached_tokens` are the prompt tokens served from the provider's cache; if the model has a
    `cached_input_per_1m` price they are charged at it instead of the normal input price.
    """
    price = find_price(prices, provider, model)
    if price is None or "input_per_1m" not in price or "output_per_1m" not in price:
        return {
            "currency": "USD", "known": False, "input": None, "output": None, "total": None,
            "model": model,
        }  # fmt: skip
    cached = min(max(cached_tokens, 0), prompt_tokens) if "cached_input_per_1m" in price else 0
    fresh = prompt_tokens - cached
    cost_in = (fresh * price["input_per_1m"] + cached * price.get("cached_input_per_1m", 0)) / PER
    cost_out = completion_tokens * price["output_per_1m"] / PER
    return {
        "currency": "USD",
        "known": True,
        "input": round(cost_in, 8),
        "output": round(cost_out, 8),
        "total": round(cost_in + cost_out, 8),
        "model": model,
    }
