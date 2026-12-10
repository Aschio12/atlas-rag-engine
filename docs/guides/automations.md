# Saved agents and automations

**Saved agents** (`/v1/workspaces/{ws}/agents`) hold a persona, the collections they may read, their tools, model and retrieval settings. Send `agent_id` with a conversation message to answer as one. The persona goes into the system prompt before the workspace rules and cannot override them. An agent only narrows what a request could already do: a model must be in `LLM_MODEL` or `AGENT_MODELS`, and if every collection an agent was limited to has been deleted it fails instead of reading everything. `GET /agent-templates` and `POST /agent-templates/{key}/clone` make a ready-made agent with sample documents (all fictional). Teams (Phase 5) and memory facts (Phase 4) already had their APIs.

**Automations** (`/v1/workspaces/{ws}/automations`, admin role to change):

| Trigger | Notes |
|---|---|
| `schedule` | five-field cron plus an IANA time zone; no closer together than `AUTOMATION_MIN_INTERVAL_S`; runs missed while the server was down fire once |
| `new_document` | a document's first successful ingest; arrivals close together share one run |
| `webhook` | `POST /v1/hooks/{id}` with `X-Atlas-Token`; the token is shown once and only its hash is stored; the body is not read |

Actions: `run_agent`, `post_summary` (Slack, a JSON webhook, or email) and `refresh_source`. A webhook address must be a public https address (the same private-network checks as URL ingestion, no redirects), is never returned by the API or put in an error, and Slack text is escaped so an answer cannot ping a channel. Email needs `SMTP_HOST` and `SMTP_FROM` and only goes to members of the workspace. When the agent has no answer, nothing is posted.

Every firing is a `queued` row in `automation_runs`, claimed with a conditional update; a run interrupted by a restart is marked failed and not retried, because it may already have posted. The scheduler runs inside the API process (`AUTOMATION_ENABLED`). Webhook addresses are stored encrypted. Email has never been sent through a real SMTP server, and no webhook has been delivered to a real Slack workspace.
