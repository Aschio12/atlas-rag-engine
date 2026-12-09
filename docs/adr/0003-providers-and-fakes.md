# Providers with deterministic fakes

## Context

Tests and CI must be free and repeatable, and users bring different models.

## Decision

Models, embedders, rerankers and the vector store sit behind small interfaces. Each has a deterministic fake.

## Consequences

The whole pipeline is tested with no network and CI can gate on metrics. The fakes rank by shared words, so their numbers say nothing about real model quality.
