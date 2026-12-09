"""Write the docs pages that come from the code: the API reference and the configuration list.

    python scripts/gen_api_docs.py     (then: mkdocs serve)

Both are git-ignored and rebuilt by the Docs workflow, so they cannot go stale.
"""

import json
from pathlib import Path

from app.core.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("get", "post", "put", "patch", "delete")


def api_reference(spec: dict) -> str:
    groups: dict[str, list[str]] = {}
    for path, operations in spec["paths"].items():
        for method in METHODS:
            operation = operations.get(method)
            if operation is None:
                continue
            text = operation.get("description") or operation.get("summary") or ""
            first = " ".join(text.strip().split("\n\n")[0].split()).replace("|", "\\|")
            tag = (operation.get("tags") or ["other"])[0]
            groups.setdefault(tag, []).append(f"| `{method.upper()}` | `{path}` | {first} |")
    lines = [
        "# API reference",
        "",
        f"Atlas {spec['info']['version']}. Generated from the code. A running server also has an "
        "interactive version at `/docs`, and the machine-readable one is [openapi.json]"
        "(openapi.json).",
        "",
        "Send `Authorization: Bearer <token>` (from `POST /v1/auth/login`) with everything under "
        "`/v1` except sign-up and sign-in. Errors are `application/problem+json`.",
    ]
    for tag in sorted(groups):
        lines += ["", f"## {tag.capitalize()}", "", "| Method | Path | What it does |"]
        lines += ["|---|---|---|", *groups[tag]]
    return "\n".join(lines) + "\n"


def configuration() -> str:
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    return (
        "# Configuration\n\nEverything is set with environment variables (or a `.env` file). This "
        f"is the whole of `.env.example`, with the defaults.\n\n```bash\n{example}```\n"
    )


def main() -> None:
    settings = Settings(_env_file=None, llm_provider="fake", embed_provider="fake")
    spec = create_app(settings).openapi()
    docs = ROOT / "docs"
    (docs / "openapi.json").write_text(json.dumps(spec), encoding="utf-8")
    (docs / "api-reference.md").write_text(api_reference(spec), encoding="utf-8")
    (docs / "guides" / "configuration.md").write_text(configuration(), encoding="utf-8")


if __name__ == "__main__":
    main()
