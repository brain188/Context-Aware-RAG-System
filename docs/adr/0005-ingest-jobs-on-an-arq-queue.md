# ADR-0005: Ingest jobs on an arq queue, run by a separate worker

- **Status:** accepted
- **Date:** 2026-11-30

## Context

`POST /api/ingest` ran `pipeline.ingest.ingest_book` in a thread inside the API process:

- the API image had to carry the pipeline (PyMuPDF, the chunk tokenizer) or answer 501;
- a long embedding run competed with queries for the same CPU and memory;
- job state lived in a dict, lost on restart;
- the endpoint only read files already in `books/` on the server.

TASKLIST 1.5 asks for an upload that returns at once, visible progress, a book that is
queryable when its job ends, and an app that no longer imports `pipeline/`. A
1,000-page book takes about an hour to embed on the laptop's CPU.

## Options

1. **Keep the in-process thread, persist its state.**
   - Against: the coupling and the CPU contention stay.
2. **arq (asyncio jobs on Redis).** Redis is already running for sessions and the cache.
   - For: async like the app; retries, job timeouts, unique job ids.
   - Against: it pins redis-py below 6.
3. **Celery or RQ.**
   - Against: synchronous workers, and Celery is heavier than one queue warrants.
4. **A hand-rolled Redis list queue.**
   - For: no dependency.
   - Against: retries, timeouts and re-running a job after a crash would be ours to
     write and test.

## Decision

Option 2, as TASKLIST names it.

- **Shared contracts.** `libs/rag_core` (installed in both environments) defines
  `IngestJobRequest` (the payload), `IngestJobStatus` (what clients poll), the Redis keys
  and a small status store. The chunk contract moves there too.
- **The API.** It streams the upload to `INGEST_UPLOAD_DIR/<sha256>.pdf` (content-addressed:
  the payload names the file, not a path, so the API and worker containers only share a
  volume). It writes a `sources` row when Postgres is configured and a `queued` status in
  Redis, then enqueues the job and returns 202.
- **The worker.** `pipeline/worker.py` runs `ingest_book` in a thread, one job at a time
  (`max_jobs=1`). It writes the stage and progress after each stage, and per batch of
  embeddings. Failing to reach Qdrant is retried with a growing delay; any other failure
  ends the job.
- **Status lives in Redis** (TTL `INGEST_JOB_TTL_SECONDS`), because the queue needs Redis
  anyway. Postgres keeps the durable history: `sources` status, plus an `ingestion_runs`
  row per attempt. It is optional, as for query logs.
- **Serialization.** Jobs cross the queue as JSON, not arq's default pickle, so a queue
  entry is readable and loading one cannot run code.
- **Cache invalidation.** The worker increments `rag:index:epoch` after every successful
  ingest, and the index version includes it. Cached answers from before a re-ingest stop
  matching even when the point count happens not to change. This replaces the old
  in-process `cache.clear()`.

## Consequences

- **The API image no longer needs the pipeline.** A test fails if any `app/` module imports
  `pipeline`. The worker has its own image (`pipeline/Dockerfile.worker`) and compose
  service.
- **redis-py goes from 8.0.1 to 5.3.1.** The app uses only commands both versions support,
  and the test suite runs on 5.3.1. Leaving arq would lift the pin.
- **Ingest needs a running worker.** Without one, jobs stay `queued` until one starts; arq
  keeps them for the job TTL.
- **Timeouts.** An attempt that exceeds `INGEST_JOB_TIMEOUT_SECONDS` is marked failed, but its
  thread cannot be stopped and finishes in the background. The timeout is set well above
  the expected hour per book.
- **Retries.** A retried attempt is safe: `ingest_book` replaces a book's chunks.
- **Duplicate uploads.** A second upload of a file that is queued or running returns the
  first job, via a per-file claim key.
- **Phase 5.** Uploads move to S3 by swapping `LocalUploadStore`. The job payload already
  names the file, not a path.
- **Tests.** `tests/test_ingest_jobs.py` runs a real arq worker in burst mode on fakeredis,
  covering the queue → worker → status path; the PDF pipeline itself is faked there.
  Ingesting a real 1,000-page upload through the API has not been run.
