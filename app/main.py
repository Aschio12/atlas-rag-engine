from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agents.manager import RunManager
from app.agents.runs import interrupt_running
from app.api import health, v1
from app.core.config import Settings, get_settings
from app.core.errors import install_error_handlers
from app.core.logging import setup_logging
from app.core.middleware import RequestContextMiddleware
from app.db.session import make_engine, make_sessionmaker
from app.graph.runner import GraphRunner
from app.ingest.fetch import fetch_url, system_resolver
from app.ingest.sources import SyncRunner
from app.ingest.worker import Worker
from app.providers.registry import Providers
from app.storage import LocalBlobStore


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings)
    providers = Providers(settings)
    engine = make_engine(settings)

    blobs = LocalBlobStore(settings.storage_dir)
    sessionmaker = make_sessionmaker(engine)
    graph_runner = GraphRunner(sessionmaker, providers, settings)
    run_manager = RunManager(sessionmaker)
    worker = Worker(sessionmaker, settings, blobs, providers, graph_runner=graph_runner)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await app.state.sync_runner.recover()  # syncs cut short by the last shutdown
        await interrupt_running(sessionmaker)  # agent runs whose process died
        if settings.worker_enabled:
            worker.start()
        yield
        await app.state.sync_runner.shutdown()
        await run_manager.shutdown()
        await graph_runner.shutdown()
        await worker.stop()
        await providers.aclose()
        await engine.dispose()

    app = FastAPI(title="Atlas RAG Engine", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.providers = providers
    app.state.engine = engine
    app.state.blobs = blobs
    app.state.worker = worker
    app.state.fetch_url = fetch_url  # replaced in tests
    app.state.url_resolver = system_resolver  # replaced in tests (no real DNS)
    app.state.sessionmaker = sessionmaker
    app.state.sync_runner = SyncRunner(app)
    app.state.graph_runner = graph_runner
    app.state.run_manager = run_manager

    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)

    app.include_router(health.router)
    app.include_router(v1.router)
    return app


app = create_app()
