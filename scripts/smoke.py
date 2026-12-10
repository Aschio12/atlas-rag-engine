"""Ask a freshly seeded demo one question over HTTP: sign in, search, answer.

Used by the Demo workflow; handy after your own `docker compose up` too:  python3 scripts/smoke.py
Settings come from the environment: API, EMAIL, PASSWORD, REQUIRE_CITATION (a real model may not
cite or may abstain, so CI only asks it for an answer), INSECURE (self-signed certificate),
ALSO_ASK (more questions separated by |: their answers are printed, nothing is checked).
"""

import json
import os
import ssl
import urllib.request

API = os.environ.get("API", "http://localhost:8000").rstrip("/")
EMAIL = os.environ.get("EMAIL", "demo@example.com")
PASSWORD = os.environ.get("PASSWORD", "demo-pass-123")
QUESTION = "What does error AUTH-4012 mean?"
CONTEXT = ssl._create_unverified_context() if os.environ.get("INSECURE") else None


def call(path: str, body: dict | None = None, token: str = "") -> dict:
    request = urllib.request.Request(
        f"{API}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"content-type": "application/json", "authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=600, context=CONTEXT) as response:
        return json.load(response)


def main() -> None:
    token = call("/v1/auth/login", {"email": EMAIL, "password": PASSWORD})["access_token"]
    workspaces = call("/v1/workspaces", token=token)["items"]
    workspace = next(w for w in workspaces if w["slug"] == "kestrel-demo")["id"]

    hits = call(f"/v1/workspaces/{workspace}/search", {"query": QUESTION}, token)["hits"]
    assert hits, "search found nothing"

    def ask(question: str) -> dict:
        reply = call(f"/v1/workspaces/{workspace}/answer", {"question": question}, token)
        print(f"{question}\n  model {reply['model']}: {reply['answer']!r}")
        print(f"  cited {[c['title'] for c in reply['citations']]}, abstained {reply['abstained']}")
        return reply

    reply = ask(QUESTION)
    for question in filter(None, os.environ.get("ALSO_ASK", "").split("|")):
        ask(question)
    assert reply["answer"].strip(), "the answer is empty"
    if os.environ.get("REQUIRE_CITATION", "1") != "0":
        assert not reply["abstained"] and reply["citations"], "expected a cited answer"


if __name__ == "__main__":
    main()
