"""A small load test with latency budgets (Phase 10.4). Needs only httpx.

    python loadtest/run.py --url http://localhost:8000 --requests 200 --concurrency 10

It registers a throwaway user, clones the Support bot template (so there is something to search),
waits for the sample documents, then sends concurrent searches and answers and compares p50 and
p95 with `loadtest/budgets.json`. Exits 1 if a budget is missed. Run the engine with
RATE_LIMIT_PER_MINUTE=0 or the limiter, not the engine, is what gets measured.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx

QUESTIONS = (
    "What is the refund window?",
    "How do I reset my password?",
    "Which plan includes priority support?",
    "How do I change my email address?",
)


async def prepare(client: httpx.AsyncClient) -> str:
    email, password = f"load-{uuid.uuid4().hex[:8]}@example.com", "load-test-password-1"
    await client.post("/v1/auth/register", json={"email": email, "password": password})
    login = await client.post("/v1/auth/login", json={"email": email, "password": password})
    client.headers["Authorization"] = f"Bearer {login.raise_for_status().json()['access_token']}"
    ws = (await client.post("/v1/workspaces", json={"name": "Load test"})).raise_for_status()
    base = f"/v1/workspaces/{ws.json()['id']}"
    cloned = await client.post(f"{base}/agent-templates/support-bot/clone")
    collection = cloned.raise_for_status().json()["collection_id"]
    for _ in range(120):
        listed = await client.get(f"{base}/collections/{collection}/documents")
        if all(d["status"] == "ready" for d in listed.json()["items"]):
            return base
        await asyncio.sleep(0.5)
    raise SystemExit("the sample documents never became ready; is the worker running?")


async def measure(client, url: str, body, total: int, concurrency: int) -> dict:
    gate = asyncio.Semaphore(concurrency)
    times: list[float] = []
    errors = 0

    async def one(n: int) -> None:
        nonlocal errors
        async with gate:
            started = time.perf_counter()
            r = await client.post(url, json=body(n))
            times.append((time.perf_counter() - started) * 1000)
            errors += r.status_code != 200

    started = time.perf_counter()
    await asyncio.gather(*(one(n) for n in range(total)))
    wall = time.perf_counter() - started
    cuts = statistics.quantiles(times, n=100)
    return {
        "requests": total,
        "errors": errors,
        "p50_ms": round(cuts[49], 1),
        "p95_ms": round(cuts[94], 1),
        "per_second": round(total / wall, 1),
    }


async def main(args) -> int:
    budgets = json.loads(Path(__file__).with_name("budgets.json").read_text())
    async with httpx.AsyncClient(base_url=args.url, timeout=60) as client:
        base = await prepare(client)
        results = {
            "search": await measure(
                client,
                f"{base}/search",
                lambda n: {"query": QUESTIONS[n % len(QUESTIONS)], "record": False},
                args.requests,
                args.concurrency,
            ),
            "answer": await measure(
                client,
                f"{base}/answer",
                lambda n: {"question": QUESTIONS[n % len(QUESTIONS)]},
                args.requests,
                args.concurrency,
            ),
        }
    missed = []
    print("| endpoint | requests | errors | p50 ms | p95 ms | per second | budget p50 / p95 |")
    print("|---|---|---|---|---|---|---|")
    for name, r in results.items():
        budget = budgets[name]
        print(
            f"| {name} | {r['requests']} | {r['errors']} | {r['p50_ms']} | {r['p95_ms']} "
            f"| {r['per_second']} | {budget['p50_ms']} / {budget['p95_ms']} |"
        )
        if r["errors"] or r["p50_ms"] > budget["p50_ms"] or r["p95_ms"] > budget["p95_ms"]:
            missed.append(name)
    print(f"\nBudgets missed: {', '.join(missed)}" if missed else "\nAll budgets met.")
    return 1 if missed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=10)
    sys.exit(asyncio.run(main(parser.parse_args())))
