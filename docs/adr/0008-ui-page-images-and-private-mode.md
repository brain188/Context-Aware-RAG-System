# ADR-0008: The Streamlit UI, page images by id, and private mode as a second pipeline

- **Status:** accepted
- **Date:** 2026-12-03

## Context

TASKLIST 1.8 asks for a Streamlit UI good enough to replace opening the PDFs. It lists:

- streamed chat with a session per tab;
- citations that open to the rendered page;
- a sidebar with library, source and date filters, and a Gemini / private Ollama toggle;
- LaTeX, and thumbs feedback;
- an upload page with job progress.

The page renderer has to find files by `source_id` from a database, never by a path the
client supplies. TASKLIST names `pipeline/page_renderer.py`, but since ADR-0005 the API
imports nothing from `pipeline/`.

## Decisions

### Where the UI lives

The UI lives in `ui/streamlit/` and talks to the API over HTTP only.
- `ragui/client.py` (HTTP) and `ragui/view.py` (payloads, math, labels) contain no
  Streamlit, so they are unit-tested.
- The pages are run headless in the tests with Streamlit's `AppTest` against a fake API.
- `st.navigation` holds two pages, Ask and Upload. The session id is kept in the URL
  (`?session=`), so a reload keeps the conversation's follow-up context.

### Page images (`app/services/page_renderer.py`, `GET /api/pages`)

- **In the API.** The renderer is an app service, not a pipeline module, because the API
  must not import `pipeline/`. It renders with PyMuPDF, which the API image now carries.
- **Lookup.**
  - The "database" is the serving build's record in Qdrant: every ingest writes each
    document's path, sha256 and source_id there. Postgres `sources` lacks books ingested
    from the CLI.
  - The client sends a `source_id` or a cited `chunk_id`, never a path; `source_id` must
    match `book:…` or `arxiv:…`.
  - A chunk leads to its document through its own payload: its `source_id`, or for v1
    chunks its `source_path`, which must be in the record. This makes page images work on
    the live v1 index before the v2 rebuild.
- **Integrity.** A file is used only while its sha256 matches the record. A replaced PDF
  never shows pages its citations were not cut from (404 with a re-ingest hint).
- **Highlighting.** With a chunk id, the chunk's lines of at least 25 characters and 3
  words are found on the page and highlighted, in memory only. Shorter lines also matched
  running heads and margin notes on a real page.
- **Caching.** A source_id names one version of one document, so pages are cached on disk
  (oldest deleted past `PAGE_CACHE_MAX_MB`) and served with
  `Cache-Control: immutable`.

### Private mode (`app/dependencies.py`)

- **Two pipelines.** With `OLLAMA_GENERATION_MODEL` set, the API builds a second
  `RagPipeline`. It shares the index, embedder, reranker, Redis and query log, but every
  LLM call goes to Ollama: answer, grading, rewrites and cache checks.
- **Per request.** A query with `"private": true` runs on it. Without the setting, the
  request is refused with 400 `private_mode_unavailable`. `GET /api/info` tells the UI
  whether the toggle is available.
- **No cloud fallback.** The private settings drop `LLM_FALLBACK_PROVIDER`, so a
  failing local model is never retried on a cloud one.
- **Separate cache.** The model names enter the settings fingerprint, so private answers
  are cached apart from cloud ones.

## Consequences

- **Private means "no cloud LLM", not "nothing leaves the machine".**
  - Query vectors go to Qdrant.
  - Conversation turns and cached answers are stored in Redis.
  - With hosted Qdrant or Redis, those still leave the machine. The README says so.
- **Page images need the PDF on the API's machine.** In Docker, books must be mounted
  where the record's paths point. Otherwise the UI shows the chunk text and says the page
  is not available.
- **Private mode was only tested with fakes.** Ollama was not running where it was
  built; the wiring and the per-request choice are covered by tests.
- **Demo GIF.** The "done when" (daily use, a demo GIF) is the user's to record.
