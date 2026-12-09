# Studio is configured at run time

## Context

Next.js fixes NEXT_PUBLIC_ variables when it builds, so a published image would only work against one engine address.

## Decision

A small script, /config.js, written when requested, hands the browser the engine address (and a demo account) from the server's environment.

## Consequences

One image for every deployment. One more request before the app starts. Builds without it still use NEXT_PUBLIC_API_URL.
