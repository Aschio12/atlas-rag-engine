# An in-house agent runner

## Context

The agent loop is a small state graph.

## Decision

It is defined the way LangGraph defines graphs (nodes, edges, conditional edges) and runs on about eighty lines of our own.

## Consequences

No dependency and errors surface at start-up. No checkpointing or parallel branches; moving to LangGraph is possible if they are needed.
