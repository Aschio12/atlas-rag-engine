# The workspace is the boundary

## Context

Several tenants share one database and one index.

## Decision

Everything belongs to a workspace. Every route checks membership and a role; non-members get 404, not 403. Search filters are added by the server after the caller's.

## Consequences

Ids cannot be probed. Each new route has to check access, so a test walks every route in the API description.
