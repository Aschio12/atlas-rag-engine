# The widget is framed by origin

## Context

A chat on someone else's website runs in a visitor's browser, so any key in the page is public.

## Decision

The widget is an iframe served by the engine, with a CSP frame-ancestors list of the allowed origins, narrow powers, its own rate limit and the workspace's quota.

## Consequences

Other websites cannot frame the chat. A script outside a browser can still call it, so limits, not the key, protect cost.
