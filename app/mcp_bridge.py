"""`atlas mcp`: for MCP clients that only speak stdio. Each line read from stdin is posted to a
running Atlas, and each reply is written to stdout as one line."""

from __future__ import annotations

import json
import sys
from typing import IO

import httpx


def bridge(
    url: str,
    key: str,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    client: httpx.Client | None = None,
) -> int:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    client = client or httpx.Client(timeout=60)
    endpoint = url.rstrip("/") + "/v1/mcp"

    def reply(payload: dict) -> None:
        stdout.write(json.dumps(payload) + "\n")
        stdout.flush()

    def fail(message_id, code: int, text: str) -> None:
        reply({"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": text}})

    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            message_id = message.get("id")
        except (ValueError, AttributeError):
            fail(None, -32700, "Parse error")
            continue
        try:
            response = client.post(
                endpoint, json=message, headers={"Authorization": f"Bearer {key}"}
            )
        except httpx.HTTPError as exc:
            if message_id is not None:
                fail(message_id, -32000, f"Cannot reach Atlas ({type(exc).__name__})")
            continue
        if message_id is None or response.status_code == 202:
            continue
        if response.status_code != 200:
            fail(message_id, -32000, f"Atlas answered HTTP {response.status_code}")
        else:
            reply(response.json())
    return 0
