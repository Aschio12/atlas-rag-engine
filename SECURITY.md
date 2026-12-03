# Security

Report a problem privately through GitHub's "Report a vulnerability" button on this repository.

## What is protected, and how

| Risk | Protection |
|---|---|
| Reading another workspace | every route checks membership and answers 404 to strangers; searches are filtered by workspace on the server after any caller's filter (`tests/test_tenancy.py` walks every route) |
| Password guessing | scrypt hashes; attempts limited per address and account |
| Request floods and runaway cost | per-workspace rate limit, daily question quota, document and storage quotas |
| SSRF through URL ingest or webhooks | public addresses only, every redirect re-checked, the connection goes to the address that was checked |
| Hostile uploads | type sniffed from bytes; limits on size, archive members, expansion ratio, XML entities, PDF pages and parsed text |
| Prompt injection from documents | sources are marked as data, suspicious passages flagged or dropped, a canary for prompt leaks |
| Stored secrets | passwords hashed; webhook tokens and API keys stored as hashes; webhook addresses encrypted |
| Browser access | explicit CORS origins (never `*`), bearer tokens rather than cookies, `nosniff`, no framing except the chat widget on its allowed sites |
| Known-vulnerable dependencies | `pip-audit` and `npm audit` in CI, Dependabot |

## Secrets

Keep them in the environment or a secret manager, never in the repository. In production set
`APP_ENV=prod` with a `JWT_SECRET` of at least 32 random characters, and a separate `SECRET_KEY`
if you want to rotate one without the other. Changing `SECRET_KEY` (or `JWT_SECRET` when it is
empty) makes stored webhook addresses unreadable: enter them again.

## Known limits

- Rate limits are counted per API process.
- There is no malware scanner: files are parsed, never executed.
- Document text, questions and answers are not encrypted at rest; use disk encryption.
- A widget site key is visible in the embedding page. The allowed-origin list stops other sites
  framing the chat, but a script outside a browser can still call it within the rate limits.
- No external penetration test has been done.
