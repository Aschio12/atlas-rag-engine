"""A throwaway workspace for evaluations that bring their own corpus (Phase 6.4, 6.5).

Builds the app in memory (SQLite, in-memory vector store), uploads every document of a corpus
folder through the real API, lets the ingestion worker process them with the chunking a
configuration asks for, and hands out an `EvalEnv` over the result. Nothing is kept afterwards.

By default the providers are the deterministic fake ones: that checks the wiring and gives a
regression baseline, and says nothing about real models. `use_env=True` uses whatever providers
the environment configures (EMBED_PROVIDER, LLM_PROVIDER, RERANK_PROVIDER, ...).
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.core.config import Settings
from app.db.base import Base
from app.db.models import Collection, Document, DocumentStatus
from app.eval.config import EvalConfig
from app.eval.runner import EvalEnv
from app.ingest.chunking.config import ChunkingConfig
from app.main import create_app

SUFFIXES = {".md": "text/markdown", ".txt": "text/plain", ".csv": "text/csv"}
PASSWORD = "evaluation-pass-1"


def scratch_settings(use_env: bool, storage: str) -> Settings:
    overrides: dict[str, Any] = {
        "app_env": "test",
        "database_url": "sqlite+aiosqlite:///:memory:",
        "storage_dir": storage,
        "worker_enabled": False,
        "ocr_enabled": False,
        "log_level": "WARNING",
        "jwt_secret": "evaluation-" + "x" * 40,
    }
    if use_env:
        return Settings(**overrides)
    fakes = {
        "llm_provider": "fake",
        "embed_provider": "fake",
        "rerank_provider": "fake",
        "vector_store": "memory",
    }
    return Settings(_env_file=None, **overrides, **fakes)


def corpus_files(corpus: Path) -> list[Path]:
    files = sorted(p for p in corpus.iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        raise ValueError(f"no documents in {corpus} (looked for {', '.join(SUFFIXES)})")
    return files


@asynccontextmanager
async def scratch_env(
    corpus: Path, config: EvalConfig, *, use_env: bool = False, settings: Settings | None = None
) -> AsyncIterator[EvalEnv]:
    storage = tempfile.mkdtemp(prefix="atlas-eval-")
    app = create_app(settings or scratch_settings(use_env, storage))
    async with app.state.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://eval") as c:
            body = {"email": "eval@example.com", "password": PASSWORD}
            await c.post("/v1/auth/register", json=body)
            token = (await c.post("/v1/auth/login", json=body)).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            ws = (await c.post("/v1/workspaces", json={"name": "eval"}, headers=headers)).json()
            chunking = config.chunking or ChunkingConfig()
            strategy = config.chunking_strategy.value if config.chunking_strategy else "recursive"
            created = await c.post(
                f"/v1/workspaces/{ws['id']}/collections",
                json={
                    "name": "corpus",
                    "chunking_strategy": strategy,
                    "chunking_config": chunking.model_dump(),
                },
                headers=headers,
            )
            created.raise_for_status()
            url = f"/v1/workspaces/{ws['id']}/collections/{created.json()['id']}/documents"
            for path in corpus_files(corpus):
                files = {"file": (path.name, path.read_bytes(), SUFFIXES[path.suffix.lower()])}
                sent = await c.post(url, files=files, headers=headers)
                if sent.status_code != 201:
                    why = sent.json().get("detail", sent.status_code)
                    raise RuntimeError(f"{path.name} was rejected: {why}")
            while await app.state.worker.run_once():
                pass
        async with app.state.sessionmaker() as session:
            documents = list((await session.execute(select(Document))).scalars())
            failed = [d.title for d in documents if d.status != DocumentStatus.READY]
            if failed:
                raise RuntimeError(f"documents failed to index: {', '.join(failed)}")
            collections = list((await session.execute(select(Collection))).scalars())
            env = EvalEnv(
                session=session,
                providers=app.state.providers,
                blobs=app.state.blobs,
                settings=app.state.settings,
                workspace_id=collections[0].workspace_id,
                collections=collections,
            )
            yield env
    finally:
        await app.state.engine.dispose()
        shutil.rmtree(storage, ignore_errors=True)
