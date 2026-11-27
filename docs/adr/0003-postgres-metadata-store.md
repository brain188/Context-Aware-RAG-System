# ADR-0003: PostgreSQL metadata store, with query rows written in the background

- **Status:** accepted
- **Date:** 2026-11-23

## Context

Everything the system knows about itself, apart from the chunks, lived in two places.
Query records went to a rotated JSONL file. Ingest jobs lived in process memory and were
lost on restart. Neither answers the questions the next phases ask:

- Which questions does the library fail on? (Feeding the eval set needs a sort and a join
  with feedback; TASKLIST 1.3 "Done when".)
- Which index build served a query, and what did it cost? (1.4 index versioning, 4.8 cost.)
- Which documents are in the library, and did their last ingest succeed? (1.5 async jobs,
  1.6 papers.)

Phase 2 (LangGraph checkpointer) and Phase 3 (recsys events) need a relational store as
well (`PROJECT_BRIEF.md` §8). Constraints: the laptop is short on memory (R7), and logging
must never block or fail an answer.

## Options

1. **Keep JSONL and add SQLite.**
   - For: no server.
   - Against: one writer at a time, and no LangGraph Postgres checkpointer. The cloud
     target (Phase 5, RDS) would need a second migration.
2. **PostgreSQL with SQLAlchemy 2 (async) + asyncpg + Alembic.**
   - For: the store the later phases need anyway, JSONB for the variable-shape fields,
     and one schema history from the laptop to RDS.
   - Against: one more container (~30 MB idle).
3. **Write query logs straight from the request path.**
   - Against: a slow or down database would add latency to every answer, or fail it.
4. **Queue query records and write them from a background task (chosen with 2).**

## Decision

Options 2 and 4.

- **Tables and schema.** `app/db/orm.py` defines `sources`, `ingestion_runs`,
  `index_versions`, `query_logs` and `feedback`. The schema changes only through Alembic
  migrations in `migrations/`. Enumerated values are strings with CHECK constraints, not
  Postgres ENUMs, so adding a value is a one-line migration.
- **Query rows.** `DatabaseQueryLog` puts each record on a bounded `asyncio.Queue`, and one
  task saves them through `QueryLogRepository`. A failed save is logged and skipped. When
  the queue is full, the record is dropped with a WARNING. The JSONL sink keeps running
  next to it (`FanoutQueryLog`), so the file still has every record while Postgres is down.
- **Optional, like Redis.** The store is optional: with `DATABASE_URL` blank the app runs
  as before. When the store is down, `/health` reports it as degraded, not unhealthy.
- **Tokens.** A per-request `UsageLedger` fills token counts. Every provider client already
  reports each call to `log_result()` with the request id, so the count needs no extra
  plumbing.

## Consequences

- **Worst queries.** Listing the 20 worst queries is one SQL statement (README, *Metadata
  store*), or `python -m evaluation.worst_queries`.
- **Lost rows.** A row can be lost: a crash before the queue drains, a full queue, or an
  outage. The JSONL file is the backstop, and nothing on the answer path depends on the row.
- **No foreign key from feedback.** `feedback` joins `query_logs` on `request_id` without
  one, because a fast click can arrive before the background write lands.
- **Tests.** They run on SQLite (aiosqlite), using JSON/JSONB and BIGINT/INTEGER type
  variants. `tests/test_migrations.py` applies the migrations and compares them with the
  ORM, so drift fails CI. Postgres-only behaviour is checked only by rendering the SQL;
  run `make migrate` against a real server before trusting a new migration.
- **Dev compose.** It gains a `postgres` service on host port 5433, because a local Windows
  install usually holds 5432. The API container migrates before it starts.
- **Rollback.** Unset `DATABASE_URL`; the JSONL log is unchanged.
