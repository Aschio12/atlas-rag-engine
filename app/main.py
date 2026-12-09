from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.agents.manager import RunManager
from app.agents.runs import interrupt_running
from app.api import health, v1, widget
from app.automations.outbound import post_webhook, send_email
from app.automations.runner import AutomationRunner
from app.core import tracing
from app.core.config import Settings, get_settings
from app.core.errors import install_error_handlers
from app.core.hardening import HardeningMiddleware
from app.core.limits import SlidingWindow
from app.core.logging import setup_logging
from app.core.middleware import RequestContextMiddleware
from app.db.session import make_engine, make_sessionmaker
from app.eval.service import interrupt_running as interrupt_evals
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
    eval_manager = RunManager(sessionmaker, max_concurrent=1)
    worker = Worker(sessionmaker, settings, blobs, providers, graph_runner=graph_runner)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await app.state.sync_runner.recover()  # syncs cut short by the last shutdown
        await interrupt_running(sessionmaker)  # agent runs whose process died
        await interrupt_evals(sessionmaker)
        tracing.setup(
            settings.otel_exporter_otlp_endpoint,
            settings.otel_service_name,
            settings.otel_exporter_otlp_headers,
        )  # a no-op without an endpoint
        if settings.worker_enabled:
            worker.start()
        if settings.automation_enabled:
            await app.state.automations.recover()
            app.state.automations.start()
        yield
        await app.state.automations.stop()
        await app.state.sync_runner.shutdown()
        await run_manager.shutdown()
        await eval_manager.shutdown()
        await graph_runner.shutdown()
        await worker.stop()
        await providers.aclose()
        await engine.dispose()
        tracing.reset()  # flush queued spans

    app = FastAPI(title="Atlas RAG Engine", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.limiter = SlidingWindow()
    app.state.providers = providers
    app.state.engine = engine
    app.state.blobs = blobs
    app.state.worker = worker
    app.state.fetch_url = fetch_url  # replaced in tests
    app.state.url_resolver = system_resolver  # replaced in tests (no real DNS)
    app.state.sessionmaker = sessionmaker
    app.state.sync_runner = SyncRunner(app)
    app.state.automations = AutomationRunner(app)
    app.state.post_webhook = post_webhook  # replaced in tests (nothing leaves the machine)
    app.state.send_email = send_email
    worker.on_ready = app.state.automations.on_document_ready
    app.state.graph_runner = graph_runner
    app.state.run_manager = run_manager
    app.state.eval_manager = eval_manager

    app.add_middleware(
        HardeningMiddleware,
        max_body_bytes=settings.max_upload_bytes,
        https=settings.app_env == "prod",
    )
    app.add_middleware(RequestContextMiddleware)
    if settings.allowed_origins:  # added last, so it is the outermost: preflights never reach auth
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.allowed_origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["authorization", "content-type", "x-request-id"],
            expose_headers=["x-request-id", "content-disposition"],
            max_age=600,
        )  # bearer tokens, not cookies: credentials stay off
    install_error_handlers(app)

    app.include_router(health.router)
    app.include_router(v1.router)
    app.include_router(widget.public)  # at the root: it is what websites embed
    return app


app = create_app()
