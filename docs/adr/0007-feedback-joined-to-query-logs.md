# ADR-0007: Feedback is checked against its query log row, then stored next to it

- **Status:** accepted
- **Date:** 2026-12-02

## Context

TASKLIST 1.7 asks for `POST /api/feedback`. A request carries the answer's request id,
thumbs up or down, an optional comment and the citation the reader opened. Each verdict
is stored in Postgres and linked to `query_logs`. It is training data for Phase 3 (ranking)
and Phase 4 (fine-tuning), and it already decides which queries `worst_queries` lists
first.

The `feedback` table exists since ADR-0003. It joins `query_logs` on `request_id` with no
foreign key, because the query row is written by a background task just after the answer.
A reader who clicks fast can send a verdict before that row exists.

## Options

1. **Store every verdict as sent.**
   - For: nothing waits.
   - Against: a mistyped or stale request id is stored forever, joins to nothing, and is
     noise in the training data.
2. **Check the verdict against its query row, waiting briefly for a row still being
   written.**
   - For: every stored verdict has its question, answer and citations.
   - Against: a verdict for a query whose row was never written (the database was
     down at the time) is refused.
3. **Keep recent answers in Redis and check against that.**
   - For: no wait.
   - Against: a Redis write on every query, and a second copy of what `query_logs`
     already holds.

## Decision

Option 2.

`app/services/feedback.py` checks each verdict against its query row before storing it.

- **The query must be logged.** The service polls `query_logs` for up to
  `FEEDBACK_QUERY_WAIT_SECONDS` (3 s) for the row. A request id still unknown after that
  gets 404.
- **A clicked citation must be one the answer cited.** `chunk_id` has to appear in the
  query row's `citations`; otherwise the request gets 422 `invalid_feedback`.
- **Feedback needs Postgres.** Without `DATABASE_URL`, or with the database failing, the
  request gets 503 `feedback_unavailable`. Unlike query logs, feedback has no JSONL
  fallback: it is only useful joined to its query.
- **Rows are append-only.** A reader who changes their mind adds a second verdict, and
  each consumer decides how to combine them. `worst_queries` lets any thumbs-down win;
  the export keeps every row.
- **Reading it.** `python -m evaluation.feedback_report` (`make feedback`) prints
  feedback joined to its query; `--jsonl` writes one training example per verdict.

## Consequences

- **Lost query rows mean lost feedback.** If a query row was dropped (database down, or the
  writer's queue full), feedback on that answer is refused. Such answers are rare and
  have no question to train on anyway.
- **The wait is short.** A fast click waits at most a few tenths of a second in practice:
  the row lands that quickly unless the database is slow.
- **Clients need the answer's request id.** It is in `Answer.request_id` and the
  `X-Request-ID` header. The Streamlit thumbs buttons (TASKLIST 1.8) post it with the
  opened citation's `chunk_id`.
- **No reader identity.** Every verdict is the single local user's. Authentication
  (TASKLIST 1.9) will add an owner column.
