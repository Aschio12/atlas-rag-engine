"""Application settings, grouped by concern and loaded from the environment / .env."""

import re
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ORIGIN = re.compile(r"https?://[A-Za-z0-9.\-\[\]:]+")

# Placeholder secrets: fine for local development, rejected in production.
INSECURE_JWT_PREFIXES = ("change-me", "dev-only", "secret")
DEV_JWT_SECRET = "dev-only-insecure-jwt-secret-do-not-use-in-production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["dev", "test", "prod"] = "dev"

    # --- logging -----------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    # --- storage -----------------------------------------------------------
    database_url: str = "postgresql+asyncpg://atlas:atlas@localhost:5432/atlas"
    qdrant_url: str = "http://localhost:6333"

    # --- documents and ingestion (Phase 2) -----------------------------------
    storage_dir: str = "./data/blobs"  # originals and parsed text; one folder per workspace
    max_upload_mb: int = Field(default=25, gt=0, le=500)
    allow_private_urls: bool = False  # let URL ingestion reach localhost / private networks
    url_fetch_timeout_s: float = Field(default=15.0, gt=0)
    embed_batch_size: int = Field(default=32, ge=1, le=512)  # texts per embedding request
    embed_max_chars: int = Field(default=8000, ge=256)  # longer texts are truncated, and counted
    # --- connectors (Phase 2.7) --------------------------------------------
    github_token: SecretStr = SecretStr("")  # optional: private repos and a higher rate limit
    github_api_url: str = "https://api.github.com"
    github_raw_url: str = "https://raw.githubusercontent.com"
    source_max_per_collection: int = Field(default=20, ge=1)
    source_sync_concurrency: int = Field(default=2, ge=1, le=8)
    ocr_enabled: bool = True  # use Tesseract for scanned PDF pages when it is installed
    ocr_language: str = "eng"  # Tesseract language code(s), e.g. "eng+deu"
    worker_enabled: bool = True  # run the ingestion worker inside the API process
    worker_poll_s: float = Field(default=1.0, gt=0)
    job_max_attempts: int = Field(default=3, ge=1)
    sse_poll_s: float = Field(default=0.5, gt=0)  # how often a job event stream checks for change
    job_backoff_s: float = Field(default=2.0, ge=0)  # doubled after every failed attempt

    # --- retrieval (Phase 3) ------------------------------------------------
    # Searches are saved with their trace for the Inspector; the newest N are kept per
    # workspace and older ones are deleted as new ones arrive. 0 turns saving off.
    retrieval_history_limit: int = Field(default=500, ge=0)

    # --- answering (Phase 4) ------------------------------------------------
    # Below this confidence the assistant says it could not find the answer instead of guessing.
    # Scores of rerankers and embedding models are not calibrated across providers: tune it.
    answer_abstain_below: float = Field(default=0.15, ge=0, le=1)
    answer_prompt_version: int | None = Field(default=None, ge=1)  # None = the latest
    answer_history_messages: int = Field(default=6, ge=0, le=40)  # recent messages sent verbatim
    answer_history_tokens: int = Field(default=1500, ge=0)  # ... and at most this many tokens
    answer_summarize_after: int = Field(
        default=4, ge=2
    )  # fold older messages once this many pile up
    memory_max_facts: int = Field(default=50, ge=0)  # long-term facts per workspace

    # --- agents (Phase 5) ---------------------------------------------------
    # A SearXNG-compatible JSON search endpoint, e.g. http://localhost:8080/search. Empty (the
    # default) means there is no web_search tool: agents only see the user's documents.
    web_search_url: str = ""

    # --- saved agents and automations (Phase 9) -------------------------------
    # Models a saved agent may pick besides LLM_MODEL, comma separated. Anything else is refused,
    # so a member cannot point answers at a model nobody agreed to pay for.
    agent_models: str = ""
    automation_enabled: bool = True  # run the scheduler inside the API process
    automation_poll_s: float = Field(default=5.0, gt=0)
    automation_min_interval_s: int = Field(default=300, ge=60)  # closest a schedule may repeat
    automation_webhook_cooldown_s: float = Field(default=10.0, ge=0)
    automation_document_delay_s: float = Field(default=30.0, ge=0)  # batches bulk uploads
    automation_timeout_s: float = Field(default=600.0, gt=0)
    # Email for the "post summary" action. Off until SMTP_HOST and SMTP_FROM are set.
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_user: str = ""
    smtp_password: SecretStr = SecretStr("")
    smtp_from: str = ""
    smtp_starttls: bool = True

    # --- limits and quotas (Phase 10.2) ---------------------------------------
    # 0 turns a limit off. Rate limits are counted in this process's memory.
    rate_limit_per_minute: int = Field(default=120, ge=0)  # questions, searches, uploads
    login_attempts_per_5min: int = Field(default=10, ge=0)  # per address and email
    widget_requests_per_minute: int = Field(default=20, ge=1)  # per visitor; a site gets 5x
    quota_documents: int = Field(default=0, ge=0)  # per workspace
    quota_storage_mb: int = Field(default=0, ge=0)
    quota_questions_per_day: int = Field(default=0, ge=0)

    # --- hardening (Phase 10.3 to 10.5) ---------------------------------------
    # Encrypts stored secrets (webhook addresses). Empty: derived from JWT_SECRET.
    secret_key: SecretStr = SecretStr("")
    max_parsed_chars: int = Field(default=5_000_000, ge=10_000)
    embed_cache_entries: int = Field(default=2000, ge=0)  # query embeddings kept in memory
    llm_fallback_provider: Literal["", "ollama", "openai", "anthropic", "fake"] = ""
    llm_fallback_model: str = ""

    # --- public deployments (Phase 11.3) --------------------------------------
    # Close both on a server anyone can reach, or strangers make workspaces and spend your money.
    registration_open: bool = True
    workspace_creation_open: bool = True

    # --- browser access (Studio) ---------------------------------------------
    # Origins a browser app may call the API from, comma separated. Empty means none, except that
    # development (APP_ENV=dev) also allows the Studio's default http://localhost:3000.
    cors_origins: str = ""

    # --- evaluation, tracing and cost (Phase 6) -------------------------------
    # Prices per million tokens, as JSON, keyed by model (or "provider:model", or "provider:*"):
    #   MODEL_PRICES='{"my-model": {"input_per_1m": 1.0, "output_per_1m": 4.0}}'
    # Atlas ships no prices (they change and differ by contract): a model without one reports its
    # cost as unknown instead of guessing. Local models can be priced at 0 explicitly.
    model_prices: dict[str, dict[str, float]] = Field(default_factory=dict)
    # Standard OpenTelemetry variables. Leave the endpoint empty for no tracing (the default).
    otel_exporter_otlp_endpoint: str = ""
    otel_exporter_otlp_headers: str = ""  # "key=value,key2=value2", e.g. for Langfuse
    otel_service_name: str = "atlas-engine"

    # --- LLM ---------------------------------------------------------------
    # "fake" needs no model or key: handy for first runs, demos and CI.
    llm_provider: Literal["ollama", "openai", "anthropic", "fake"] = "ollama"
    llm_model: str = ""  # empty = the provider's default (see resolved_llm_model)
    ollama_url: str = "http://localhost:11434"
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"  # any OpenAI-compatible server
    anthropic_api_key: SecretStr = SecretStr("")

    # --- embeddings / reranking -------------------------------------------
    embed_provider: Literal["ollama", "openai", "fake"] = "ollama"
    embed_model: str = ""  # empty = the provider's default
    # "none" disables reranking: a search that asks for it gets a clear error.
    rerank_provider: Literal["none", "fake", "llm", "cohere", "local"] = "none"
    rerank_model: str = ""  # empty = the provider's default (see resolved_rerank_model)
    rerank_api_key: SecretStr = SecretStr("")
    # Cohere by default; Jina (https://api.jina.ai/v1) and servers copying the API also work.
    rerank_base_url: str = "https://api.cohere.com/v2"
    rerank_cache_entries: int = Field(default=20_000, ge=0)  # (query, passage) scores kept
    rerank_cache_ttl_s: float = Field(default=3600.0, gt=0)

    # --- vector store ------------------------------------------------------
    vector_store: Literal["qdrant", "memory"] = "qdrant"
    qdrant_api_key: SecretStr = SecretStr("")

    # --- auth --------------------------------------------------------------
    jwt_secret: SecretStr = SecretStr(DEV_JWT_SECRET)
    jwt_ttl_minutes: int = Field(default=60 * 24, gt=0)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def resolved_llm_model(self) -> str:
        defaults = {
            "ollama": "llama3.1:8b",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-sonnet-5-5",
            "fake": "fake-llm",
        }
        return self.llm_model or defaults[self.llm_provider]

    @property
    def allowed_models(self) -> list[str]:
        """The server's model first, then the extra ones agents may use."""
        extra = [m.strip() for m in self.agent_models.split(",") if m.strip()]
        return list(dict.fromkeys([self.resolved_llm_model, *extra]))

    @property
    def email_enabled(self) -> bool:
        return bool(self.smtp_host and self.smtp_from)

    @property
    def resolved_embed_model(self) -> str:
        defaults = {
            "ollama": "nomic-embed-text",
            "openai": "text-embedding-3-small",
            "fake": "fake-embed",
        }
        return self.embed_model or defaults[self.embed_provider]

    @property
    def allowed_origins(self) -> list[str]:
        origins = [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]
        if not origins and self.app_env == "dev":
            origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
        return origins

    @property
    def resolved_rerank_model(self) -> str:
        defaults = {
            "none": "",
            "fake": "fake-rerank",
            "llm": self.resolved_llm_model,
            "cohere": "rerank-v3.5",
            "local": "BAAI/bge-reranker-base",
        }
        return self.rerank_model or defaults[self.rerank_provider]

    @model_validator(mode="after")
    def _validate(self) -> "Settings":
        secret = self.jwt_secret.get_secret_value()
        if self.app_env == "prod" and (
            len(secret) < 32 or secret.lower().startswith(INSECURE_JWT_PREFIXES)
        ):
            raise ValueError(
                "JWT_SECRET must be a real secret of at least 32 characters when APP_ENV=prod "
                "(generate one with: openssl rand -hex 32)"
            )
        for origin in self.allowed_origins:
            # "*" would let any website call the API with a token it got hold of
            if not _ORIGIN.fullmatch(origin):
                raise ValueError(
                    f"CORS_ORIGINS entry {origin!r} must be like https://app.example.com"
                )
        if self.llm_provider == "openai" and not self.openai_api_key.get_secret_value():
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        if self.llm_provider == "anthropic" and not self.anthropic_api_key.get_secret_value():
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        for provider, key in (
            ("openai", self.openai_api_key),
            ("anthropic", self.anthropic_api_key),
        ):
            if self.llm_fallback_provider == provider and not key.get_secret_value():
                raise ValueError(
                    f"{provider.upper()}_API_KEY is required for LLM_FALLBACK_PROVIDER={provider}"
                )
        if self.embed_provider == "openai" and not self.openai_api_key.get_secret_value():
            raise ValueError("OPENAI_API_KEY is required when EMBED_PROVIDER=openai")
        if self.rerank_provider == "cohere" and not self.rerank_api_key.get_secret_value():
            raise ValueError("RERANK_API_KEY is required when RERANK_PROVIDER=cohere")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
