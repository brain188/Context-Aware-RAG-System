# ADR-0009: API keys checked in middleware, rate limits as Redis token buckets

- **Status:** accepted
- **Date:** 2026-12-03

## Context

TASKLIST 1.9 is the minimum before the API leaves localhost:

- an `X-API-Key` on every route except `/health`, compared in constant time, with only
  the key's hash in the config;
- a per-key rate limit kept in Redis.

Done when unauthenticated calls get 401 and bursts get 429, both in the standard
`ErrorResponse` envelope.

## Options

1. **A FastAPI dependency on each router.**
   - Against: a router added later is open until someone remembers the dependency, and
     unknown paths (404s) are answered without a key.
2. **One pure-ASGI middleware.**
   - For: it covers every route, including future ones and unknown paths, and leaves SSE
     streams untouched, like `RequestIdMiddleware`.

For the rate limit:

1. **A fixed window (INCR + EXPIRE).**
   - Against: it lets through twice the limit at a window edge.
2. **A token bucket in one Lua script.**
   - For: it is atomic across concurrent requests and API processes, takes one round trip,
     and its burst and rate are tuned separately.

## Decision

`app/security/middleware.py` (pure ASGI), with option 2 for both.

- **Keys.** `API_KEYS=name:sha256hex,...`.
  - Keys are 256-bit random tokens from `python -m app.security.auth new-key NAME`, so
    plain SHA-256 is enough. There is no password to stretch.
  - A presented key is hashed and compared with every stored hash by
    `hmac.compare_digest`, with no early exit.
  - A malformed `API_KEYS` fails at startup.
  - The key's name identifies the caller in logs, in rate-limit buckets and on
    `request.state.api_key_name`. The key itself is never logged.
- **No keys.**
  - Dev: allowed, with a startup WARNING; callers are rate-limited by address.
  - `ENVIRONMENT=prod`: the API refuses to start.
- **What is open.**
  - `/health` and `/health/live` never need a key and are never limited.
  - `/docs`, `/redoc` and `/openapi.json` are open in dev and need a key in prod.
- **Two buckets per caller.**
  - **Expensive:** `POST /api/query`, `/api/query/sync` and `/api/ingest` spend LLM calls
    or an hour of CPU. Default 20/min, bursts of 5.
  - **Default:** everything else, including the UI's job polling and page images.
    Default 300/min, bursts of 60.
- **Refusals.** 401 `unauthorized` (with `WWW-Authenticate`) and 429 `rate_limited`
  (with `Retry-After`) in `ErrorResponse`, carrying the request id.
- **Redis down.** Requests are allowed (fail open, a WARNING at most once a minute).
  Sessions and the cache use the same Redis; refusing every request during an outage
  would lock the owner out of their own library.

## Consequences

- **Clients need a key.**
  - The UI sends `RAG_API_KEY`; its 401 message says so.
  - The eval harness and the worker run in-process or off the queue and are not
    affected.
- **Rate-limit clock.** The token-bucket time comes from the API process's clock, not
  Redis's: tests can control it. Several API hosts with skewed clocks would meter
  slightly unevenly, which is acceptable at this scale.
- **Tests.** The Lua script runs in tests on fakeredis, which needs `lupa`
  (`fakeredis[lua]`). It was also run against the real Redis Cloud: of 8 concurrent
  requests with a burst of 3, exactly 3 passed.
- **Not covered:** key rotation (add the new entry, then drop the old one), per-key
  quotas over days, and owner columns on feedback and query logs. They come with
  multi-user work in Phase 5.
