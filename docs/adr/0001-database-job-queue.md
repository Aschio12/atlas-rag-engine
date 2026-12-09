# The database is the job queue

## Context

Ingestion has to survive crashes and retries. The data already lives in Postgres, and the target machine is small.

## Decision

Jobs are rows with a lease. A worker claims one with a compare-and-set update; a dead worker's lease expires and the job is claimed again. No Redis or Celery.

## Consequences

One service fewer. Delivery is at least once, so every stage has to be idempotent. Very high ingestion volume would need a real queue; callers only use a few functions, so it can be swapped.
