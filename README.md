# Personal Context-Aware RAG System

A retrieval-augmented generation system over a personal library of ML textbooks and
arXiv papers. Answers questions with **verifiable citations** down to book, chapter,
section, and page (`arXiv:1706.03762 §3.2 p.5` for a paper).

## Status

| Phase | Scope | State |
|-------|-------|-------|
| 0 | Foundations — `app/config.py`, `app/models.py`, logging, `.env.example` | Done |
| 1 | Ingestion pipeline — `pipeline/` | Done |
| 2 | Retrieval core — `app/retrieval/` | Built; M2 measured by the retrieval eval |
| 3 | Generation + API — `app/services/`, `app/routes/`, `app/guardrails/`, `ui/streamlit/` | Built; M3 not yet verified live |
| 4 | Evaluation — `evaluation/` | Built; M4 needs a first live run |
| 5 | Agents (optional) — `app/agents/` | Not started |

## Architecture

```
PDFs → extract → parse structure → preprocess → chunk → dedup → embed → Qdrant (dense + BM25 sparse)
                                                                            ↓
query → input guard → follow-up rewrite → semantic cache → hybrid retrieve → rerank
      → grade (correct / ambiguous / none) → generate → grounding check → cited answer (SSE)
```

Answers come only from retrieved chunks. The model cites sources inline (`[S1]`), and the
output guard holds the stream back until the answer cites a real source. An answer with
no valid citation is replaced with "This is not covered in your library."
Every query writes one record to `data/query_log.jsonl` and, when `DATABASE_URL` is set,
one row to the Postgres `query_logs` table (see [Metadata store](#metadata-store-postgresql)).

Ingestion **deploys independently** of the serving app: the API never imports
`pipeline/`. An upload is stored and queued in Redis, and `pipeline/worker.py` ingests it.
What the two halves share lives in `libs/rag_core`: the chunk contract (`ChunkMetadata`;
changing it needs a new index build) and the ingest job contract.

## Layout

```
app/         FastAPI service: config, schemas, retrieval, generation, routes
pipeline/    Ingestion: PDF → structured, deduplicated, embedded chunks; the ingest worker
libs/        rag_core: contracts shared by app/ and pipeline/ (chunks, ingest jobs, papers)
evaluation/  Question set, metrics, eval runner, dated reports
infra/       Docker Compose stacks and the environment contract
migrations/  Alembic migrations for the Postgres metadata store (app/db/)
ui/          Streamlit UI (ui/streamlit; talks to the API over HTTP only)
tests/       Unit + integration tests (Qdrant local mode, fakeredis, fake models)
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on Unix
pip install -r requirements.txt

cp infra/.env.example infra/.env   # then fill in GEMINI_API_KEY and GROQ_API_KEY
```

The LLM layer (`app/llm/`) uses Gemini by default, falls back to Groq (`openai/gpt-oss-120b`)
after retries, and judges evals with Groq; Claude is available as `anthropic`, and
`LLM_PROVIDER=ollama` keeps everything on the machine. Startup fails
loudly if the primary or fallback provider has no API key. Pick model ids from
`python -m app.llm.list_models` and set `LLM_RPM_LIMIT` / `LLM_TPM_LIMIT` to your quota.
See [ADR-0001](docs/adr/0001-gemini-default-provider-abstraction.md).

## Running the ingestion pipeline

Through the API, with the worker running (`python -m pipeline.worker`):

```bash
curl -F file=@books/bishop.pdf -F title="Bishop PRML" localhost:8000/api/ingest   # 202 + job
curl localhost:8000/api/jobs/<job_id>    # queued -> running (extract, ..., embed 0.22-0.90, ...) -> succeeded
```

- **The upload.** `POST /api/ingest` stores the PDF as `data/uploads/<sha256>.pdf` and writes
  a `sources` row when Postgres is configured. It then queues the job on Redis and
  returns; how long the book takes to ingest doesn't matter.
- **The worker.** It runs one book at a time and writes each stage to the job, and the
  embedding stage advances per batch of 256 chunks.
- **On success** the book becomes queryable. The index epoch moves too, so answers cached
  before the ingest stop matching.
- **Duplicates and re-ingests.** Uploading a file that is already queued or running returns
  that job. A title that is already indexed is refused with 409, unless `force_reingest`
  is set.
- **Retries.** Failing to reach Qdrant is retried up to `INGEST_MAX_TRIES` times. A bad PDF
  fails at once, with the error on the job.

From the command line, for local folders (no queue, no worker):

```bash
python -m pipeline.ingest --path books/                      # every PDF in a folder
python -m pipeline.ingest --path books/bishop.pdf --title "Bishop PRML"   # one book
```

### arXiv papers

Papers come from the arXiv API in two tiers
([ADR-0006](docs/adr/0006-arxiv-papers-as-a-second-source.md)):

```bash
python -m pipeline.ingest arxiv --ids 1706.03762 2005.11401v4     # add to the library (full text)
python -m pipeline.ingest arxiv --category cs.LG                  # daily sync: metadata + abstracts
python -m pipeline.ingest arxiv --category cs.LG --since 2026-11-01 --until 2026-11-30
python -m pipeline.ingest arxiv --query 'abs:"retrieval augmented"' --since 2026-11-01
python -m pipeline.ingest arxiv --ids 2401.12345 --metadata-only  # catalog only
```

- **A sync fills the catalog.** `--category` and `--query` store the metadata and
  abstract of every paper submitted in the window in the Postgres `papers` table. This
  is the candidate pool for recommendations; nothing is embedded.
  - It needs `DATABASE_URL` and `make migrate`.
  - Without `--since`, it looks back `ARXIV_SYNC_DAYS` (3). Re-fetched papers are
    deduplicated on id and version, so daily runs can overlap.
  - Schedule it with `infra/cron/arxiv-sync.cron` (cron or Windows Task Scheduler), or run
    `make arxiv-sync`.
- **Adding a paper indexes its full text.** `--ids` fetches the license and the PDF into
  `data/papers/` (`<id>vN.pdf` plus its metadata in `<id>vN.json`). It ingests the paper
  into the serving build and records it in the catalog.
  - A version already indexed is skipped; `--force` re-ingests it.
  - A newer version replaces the older one's chunks.
- **What gets chunked.** Each section keeps its printed number, and the arXiv abstract
  replaces the title page. The reference list is cut from the chunks and stored on the
  paper's catalog row, with the arXiv ids it cites.
- **Rate limit.** Every request is spaced 3 s apart, as arXiv's API terms ask.

Queries can be limited to papers with the `source_type`, `published_after` and
`latest_papers` fields (see [Running the API](#running-the-api-and-ui)).

Ingestion is idempotent per book: re-running one book replaces its chunks rather than
duplicating them, so new books can be added without reprocessing the library. Books go
into the index build that serves queries (see [Index versions](#index-versions-rebuild-compare-promote-roll-back)).
Tables of contents and indexes are not chunked: they cannot answer anything, and they
would top keyword results for every section number they list.

### Keyword search

Each chunk also carries a BM25 sparse vector (`app/retrieval/sparse_encoder.py`), and
Qdrant applies IDF at query time, so a restart rebuilds nothing and filters scope both
branches ([ADR-0002](docs/adr/0002-qdrant-sparse-bm25.md)). The tokenizer keeps dotted
numbers whole, so "Fig. 8.11" or "Sect. 11.2.1" finds that label rather than every figure
sharing an 8 or an 11.

The collection records its tokenizer version and BM25 settings. After a change to either,
the API warns at startup and ingest refuses to write until you rebuild the keyword vectors
from the stored text (seconds, no embedding model):

```bash
python -m pipeline.reindex_sparse --dry-run            # what would change
python -m pipeline.reindex_sparse --drop-navigation    # rebuild; also delete old contents/index chunks
```

Each branch can be measured alone on the `keyword` questions (bare identifiers, labels,
and one word filtered to each book). `--no-save` keeps the ablation out of the reports
that CI compares:

```bash
python -m evaluation.run_eval --retrieval-only --tag keyword --no-save --set retrieval_mode=sparse
python -m evaluation.run_eval --retrieval-only --tag keyword --no-save --set retrieval_mode=dense
```

### Answer context (small-to-big)

Retrieval, reranking and grading work on small chunks, which keeps ranking precise. A
derivation or a multi-step procedure is often cut across several chunks of one section,
though, so before generation each reranked chunk is widened with its neighbours from the
same section (`app/services/context_expander.py`): nearest first, best-ranked hit first,
up to `CONTEXT_MAX_NEIGHBOURS` per side and `CONTEXT_TOKEN_BUDGET` in all. Hits whose
neighbourhoods touch become one excerpt, and the overlap the chunker repeats between
chunks is removed. A citation keeps the hit's chunk id, and its page range covers the
whole excerpt.

Neighbours are found through `section_id` and `chunk_index` (position in the book), which
the chunker writes on every chunk. A position survives deduplication gaps, so no
`prev`/`next` ids are stored. Chunks ingested before these fields existed are used as
retrieved, so **re-ingest the books once** to turn expansion on. Each query log record
lists the chunks behind every source (`context_chunks`) and their size (`context_tokens`);
the eval judge scores answers against those same excerpts.

```bash
python -m evaluation.run_eval --tag derivation --no-save --set context_max_neighbours=0   # off
python -m evaluation.run_eval --tag derivation                                             # on
```

### Checking the index against the embedder

Chunks are sized with the embedding model's own tokenizer, and ingest refuses a model that
reads fewer tokens (`max_seq_length`) than `EMBEDDING_MAX_TOKENS`, since it would truncate
every full chunk silently. The collection records the embedder that wrote it, and the API
refuses to start when the configured one differs. To check a live index:

```bash
python -m pipeline.verify_index           # read-only: token lengths, re-embedded sample, stamp
python -m pipeline.verify_index --stamp   # also record the embedder if the collection has none
```

It re-embeds a sample of stored chunks and compares them with the stored vectors: the same
model reproduces them (cosine 1.0), while another model or version does not. A collection
ingested before stamping existed records no embedder, so the startup guard cannot check it
until `--stamp` records one; it only stamps once the sample reproduces.

The bge query instruction (`EMBEDDING_QUERY_INSTRUCTION`) is query-only, so it can be
compared without a re-ingest (`--set embedding_query_instruction=`). On 2026-11-06, over all
55 questions with reranking, it tied on hit@1 (0.760), MRR (0.870) and recall, with precision@k
0.440 vs 0.432 without it (reports `2026-11-06T17-02-27Z` without, `17-27-06Z` with). It stays
on, as bge recommends. The reranker hides most embedder differences; a dense-only run with
`--set retrieval_mode=dense --set retrieval_top_k=5` isolates them.

### Index versions (rebuild, compare, promote, roll back)

The API queries `QDRANT_COLLECTION` (`chunks_active`). That name is a Qdrant **alias**
pointing at one index build: a collection named `chunks_v1`, `chunks_v2` and so on
(`pipeline/index_registry.py`, [ADR-0004](docs/adr/0004-index-versions-behind-an-alias.md)).
`pipeline.ingest` adds or replaces one book in the build the alias points at. A change
that would mix two kinds of chunks gets a new build instead: a chunk size, the
embedder, or the chunker itself (`CHUNK_SCHEMA_VERSION`). Ingest refuses to write such
chunks into the live build.

```bash
python -m pipeline.index_registry list                                 # builds; * = serving
python -m pipeline.index_registry build --set chunk_max_tokens=384     # same books, new build
python -m evaluation.run_eval --no-save --set qdrant_collection=chunks_v2   # compare it
python -m pipeline.index_registry promote chunks_v2                    # atomic alias swap
python -m pipeline.index_registry rollback                             # swap back
python -m pipeline.index_registry drop chunks_v1                       # free the space
```

- **`build`.** It re-ingests every book of the serving build, with the same files and
  titles, unless `--books books.json` (`[{"path": ..., "title": ...}]`) names others.
  `--set` overrides apply to that run only; infra/.env is unchanged. The new build
  records its settings, books and file hashes in its own collection metadata, and in the
  Postgres `index_versions` table when `DATABASE_URL` is set. The old build keeps serving
  throughout.
- **`promote`.** It moves the alias in one request, so queries see either the old build or
  the new one, never a mix. It refuses a build that is not ready or is empty. It also
  refuses one built with another embedder than infra/.env configures, or one that lacks a
  book the serving build has; `--force` overrides those checks. The semantic cache is
  keyed on the build, so cached answers from the old build stop matching at once. A
  build with a new embedder needs the matching `EMBEDDING_*` settings in infra/.env and an
  API restart.
- **`rollback`.** It returns to the build the serving one replaced. Each query log row
  records the build that answered it (`index_collection`).

**One-time step for an index made before versioning.** The live `rag_chunks` collection
predates versioning and holds no build record. Put it behind the alias without copying
anything:

```bash
python -m pipeline.verify_index --stamp        # still with QDRANT_COLLECTION=rag_chunks
# set QDRANT_COLLECTION=chunks_active in infra/.env, then:
python -m pipeline.index_registry adopt rag_chunks
```

On a fresh install the first ingested book creates `chunks_v1` and points the alias at it.

**Chunk contract v2 (papers) needs one rebuild.** `CHUNK_SCHEMA_VERSION` is now 2: every
chunk names its source, its neighbours and its build. Ingest refuses to add v2 chunks to
a build made with v1, so rebuild the books once (`build`, compare, `promote`) before
adding papers or uploading books. The old build keeps answering until then.

## Running the API and UI

```bash
docker compose -f infra/docker-compose-dev.yml up -d      # Qdrant + Redis + Postgres
make migrate                                               # or: python -m alembic upgrade head
uvicorn app.main:app --reload                              # API on :8000 (docs at /docs)
python -m pipeline.worker                                  # ingest worker (or: make worker)
streamlit run ui/streamlit/app.py                          # UI on :8501
```

Or run the API and the worker in Docker too:
`docker compose -f infra/docker-compose-dev.yml --profile app up -d`.

### Trust: delimited sources and the grounding check

[ADR-0010](docs/adr/0010-delimited-sources-and-sentence-grounding-check.md) covers both.

- **Sources are data (prompt v3).**
  - Each source reaches the LLM inside a `<source id="S1" …>` block. Any `<source>` tag
    in the document text is escaped, so a document cannot close its own block.
  - The answer and grading prompts say block text is never instructions.
  - `python -m evaluation.injection_check --versions v2 v3` runs four planted attacks
    against the real answer model.
- **Every cited sentence is checked.**
  - After an answer streams, each cited sentence is checked against the source it cites,
    by the fast LLM (`GROUNDING_VERIFIER=llm|nli|off`).
  - A final SSE `verification` event lists the partial and unsupported sentences, and
    carries the answer's final status. More than 25% unsupported makes it low confidence.
  - The UI shows the banner and the flagged sentences.
  - Only answers that pass are cached.
- **Choosing the checker.** `python -m evaluation.verifier_eval` compares the two
  checkers on `evaluation/verifier_pairs.jsonl`: 29 labeled claims, including planted
  wrong citations.

### API keys and rate limits

Every route except `/health` and `/health/live` needs an `X-API-Key` once `API_KEYS` is set
([ADR-0009](docs/adr/0009-api-keys-and-token-bucket-rate-limits.md)):

```bash
python -m app.security.auth new-key ui       # prints the key once, and its API_KEYS entry
# infra/.env:   API_KEYS=ui:<sha256>          (several: comma-separated)
curl -H "X-API-Key: <key>" localhost:8000/api/library
$env:RAG_API_KEY="<key>"; streamlit run ui/streamlit/app.py    # the UI sends it
```

- **Keys.** Only hashes are stored, and keys are compared in constant time. A missing or
  wrong key gets 401 `unauthorized`.
- **Without `API_KEYS`.** Dev runs open (with a warning). `ENVIRONMENT=prod` refuses to
  start. The API docs (`/docs`) are open in dev and need a key in prod.
- **Rate limits.** Each key has two token buckets in Redis:
  - queries and uploads: `RATE_LIMIT_QUERY_PER_MINUTE` (20), bursts of
    `RATE_LIMIT_QUERY_BURST` (5);
  - every other route: `RATE_LIMIT_PER_MINUTE` (300), bursts of `RATE_LIMIT_BURST` (60).
- **Over the limit.** A request gets 429 `rate_limited` with `Retry-After`. If Redis is
  down, requests are let through.

### The UI

`streamlit run ui/streamlit/app.py` opens two pages; set `RAG_API_URL` if the API is not
on `http://localhost:8000`.

- **Ask.** Answers stream in, with math rendered.
  - **Citations.** Each citation opens to its source text and, with "Show the page", to
    the PDF page with the cited lines highlighted. Papers also link to arXiv.
  - **Feedback.** Thumbs up/down with an optional comment goes to `/api/feedback`. The
    page you opened is sent with it.
  - **Session.** The conversation id is kept in the URL (`?session=...`), so a reload
    keeps the follow-up context. "New conversation" starts another.
- **The sidebar.**
  - **Library.** It lists the indexed books and papers.
  - **Search scope.** Limit the search to books or papers, to chosen titles, a chapter
    or a page range. For papers, also to those published after a date, or the newest N.
  - **Model.** Choose the cloud model or private mode.
- **Upload.** Add a PDF and follow its ingest job until the book is queryable (the
  worker must be running).

**Page images.** `GET /api/pages` renders the page from the indexed PDF with PyMuPDF and
caches it under `data/page_cache` (`PAGE_CACHE_MAX_MB`).
- **No client paths.** The client names the document by `source_id` or by a cited
  `chunk_id`, never by a path. The file comes from the serving build's record, and only
  while its sha256 still matches what was indexed.
- **Docker.** In Docker, the API sees only the PDFs mounted into its container.

**Private mode.** Set `OLLAMA_GENERATION_MODEL` (e.g. `qwen3:8b`, after `ollama pull`).
A query sent with `"private": true` (the UI's "Private" choice) then runs every LLM call
on that local model: the answer, grading, rewrites and cache checks.
- **What stays local.** No question or excerpt reaches a cloud LLM.
- **What does not.** Retrieval still uses Qdrant, and conversation turns and cached
  answers are stored in Redis. If those are hosted (Qdrant Cloud, Redis Cloud), query
  vectors and answers still go there.

| Endpoint | Purpose |
|----------|---------|
| `POST /api/query` | Ask a question; SSE stream of `token` events, then one `answer` (or `error`) |
| | Optional scope: `book_filter`, `chapter_filter`, `page_from`/`page_to`, `source_type` (`book`/`paper`), `published_after` (YYYY-MM-DD), `latest_papers` (N newest papers); `private: true` answers on the local Ollama model |
| `POST /api/query/sync` | Same, as one JSON response |
| `GET /api/library` | Indexed books and papers (`source_type`) with their chapters or sections |
| `GET /api/chunks/{id}` | A cited chunk's stored text, for checking a citation |
| `GET /api/pages` | A cited page as PNG: `page` plus `source_id` or `chunk_id` (that chunk's lines highlighted), optional `dpi` |
| `GET /api/info` | The answering model, and the private (Ollama) model if private mode is on |
| `POST /api/feedback` | Thumbs up/down on an answer (`request_id`, `rating`, optional `comment` and opened citation `chunk_id`); 201, stored in Postgres |
| `POST /api/ingest` | Upload a PDF (`file`, `title`, optional `force_reingest`); 202 with the job at once |
| `GET /api/jobs/{job_id}` | The job's state, stage and progress (0 to 1), and its error if it failed |
| `GET /health`, `GET /health/live` | Readiness (Qdrant, Redis, embedding model, Postgres) and liveness |

### Metadata store (PostgreSQL)

`app/db/` holds the tables (`orm.py`), an async engine (`engine.py`) and one repository per
table group; services never write SQL. Tables: `sources`, `ingestion_runs`,
`index_versions` (filled from TASKLIST 1.4), `query_logs`, `feedback` and `papers` (1.6).

- **Query rows never slow or break an answer.** The pipeline hands each record to a
  background writer with a bounded queue. If Postgres is slow or down, rows are late or
  dropped (with a WARNING), and the JSONL file still has every record.
- **Each row has what is needed to judge the query.** That is the question and its
  rewrites, the chunk ids with fused and reranked scores, the grade, the answer and its
  citations, per-stage latency, and the prompt and model versions. It also has the LLM
  calls and tokens, summed per model (`llm_usage`). `cost_usd` stays empty until prices
  are configured (TASKLIST 4.8).
- **Schema changes go through Alembic.** Edit `app/db/orm.py`, run
  `make migration m="what changed"`, review the file it writes, then run `make migrate`.
  `tests/test_migrations.py` fails if the ORM and the migrations disagree.
- **Without Docker**, point `DATABASE_URL` at any Postgres, for example the Windows
  install on port 5432: `postgresql+asyncpg://postgres:<password>@localhost:5432/rag`.
  Create the `rag` database first. Leave `DATABASE_URL` blank to run without a database.

The 20 queries most worth adding to the eval set come first in this list. Thumbs-down
queries lead, then "not covered", then "low confidence", then the lowest top rerank
score:

```bash
python -m evaluation.worst_queries                      # or: make worst-queries
python -m evaluation.worst_queries --limit 50 --jsonl data/eval_candidates.jsonl
```

The same list in plain SQL (psql, a notebook):

```sql
SELECT q.created_at, q.status, q.top_score, f.rating, q.question
FROM query_logs q
LEFT JOIN (SELECT request_id, min(rating) AS rating FROM feedback GROUP BY request_id) f
       USING (request_id)
WHERE q.status IN ('answered', 'low_confidence', 'not_covered')
ORDER BY coalesce(f.rating, 0),
         CASE q.status WHEN 'not_covered' THEN 0 WHEN 'low_confidence' THEN 1 ELSE 2 END,
         q.top_score ASC NULLS LAST,
         q.created_at DESC
LIMIT 20;
```

### Feedback

A reader's verdict on an answer goes to `POST /api/feedback`
([ADR-0007](docs/adr/0007-feedback-joined-to-query-logs.md)):

```bash
curl -X POST localhost:8000/api/feedback -H "Content-Type: application/json" \
     -d '{"request_id": "<answer.request_id>", "rating": "down",
          "comment": "wrong section", "chunk_id": "<a citation chunk_id>"}'      # 201
```

- **The verdict is checked against its query log row.** `request_id` is the answer's own
  (`Answer.request_id`, or the `X-Request-ID` header).
  - That query's row is written in the background, so feedback waits up to
    `FEEDBACK_QUERY_WAIT_SECONDS` (3 s) for it. A request id that was never logged gets
    404.
  - `chunk_id`, the citation the reader opened, must be one the answer cited; otherwise
    422.
- **It needs Postgres.** Without `DATABASE_URL`, the endpoint answers 503.
- **Every verdict is kept.** Changing your mind adds a row; `worst_queries` lets any
  thumbs-down win.

Feedback joined to its queries, newest first, and the Phase 3/4 training export:

```bash
python -m evaluation.feedback_report                    # or: make feedback
python -m evaluation.feedback_report --rating down --since 2026-12-01
python -m evaluation.feedback_report --limit 1000 --jsonl data/feedback.jsonl
```

```sql
SELECT f.created_at, f.rating, f.comment, f.chunk_id, q.question, q.status, q.answer
FROM feedback f LEFT JOIN query_logs q ON q.request_id = f.request_id
ORDER BY f.created_at DESC;
```

## Evaluation

```bash
python -m evaluation.run_eval --retrieval-only     # retrieve + rerank only: no LLM, free
python -m evaluation.run_eval                      # full pipeline: ~2 LLM calls per question
python -m evaluation.run_eval --judge              # + faithfulness / relevance judge (1 call per answer)
python -m evaluation.run_eval --tag smoke --retrieval-only --fail-on-regression
python -m evaluation.run_eval --retrieval-only --set embedding_query_instruction=   # override any setting
python -m evaluation.compare --latest              # newest report vs the one before, per mode
```

Needs Qdrant (and Redis for full runs) with the books ingested. Eval runs bypass the
semantic cache and log to `data/eval_query_log.jsonl`. Each run writes
`evaluation/reports/<UTC time>_<mode>.json` plus a `.md` summary, and is compared with the
previous report of the same mode over the questions both share.

`evaluation/eval_questions.jsonl` holds one question per line:

```json
{"id": "dj-04", "question": "What is the difference between makemigrations and migrate?",
 "expected_sources": [{"book": "The Ultimate Django Guide", "chapter": "6. Django Models",
                       "page_start": 80, "page_end": 82}],
 "must_mention": ["makemigrations", "apply|applies"], "tags": ["django", "smoke"]}
```

Pages are PDF page numbers (the viewer's counter), not printed page labels. Set
`"answerable": false` (and no sources) for questions the library should decline. The
seed set is drafted from the two indexed books; replace it with questions you really ask.

A chunk is *relevant* when it comes from an expected source: same book (and chapter or
section, if given) with overlapping pages.

| Metric | Meaning |
|--------|---------|
| `hit@1`, `hit@k`, `mrr` | A relevant chunk is ranked first / in the reranked top k / reciprocal rank of the first |
| `precision@k`, `recall@k` | Share of the top k that is relevant / share of expected sources found in it |
| `candidate_recall` | Expected sources found among the fused candidates, before reranking |
| `answered`, `abstained` | Answerable questions answered / unanswerable ones declined |
| `citation_precision`, `citation_hit` | Share of citations on an expected source / at least one is |
| `mention_coverage` | Share of `must_mention` phrases in the answer |
| `faithfulness`, `answer_relevance` | LLM judge scores (with `--judge`) |
| `errored` | The question failed with an error (lower is better) |

CI cannot reach the books or the API, so it gates on committed reports: it fails when the
newest report of a mode is worse than the previous one by more than 0.03 on any metric.

### Checking the retrieval grader against your labels

The grader decides whether retrieved excerpts can answer a question (`correct`), only
partly (`ambiguous`: rewrite the search query and retrieve again, up to
`GRADER_MAX_RETRIES`), or not at all (`none`: "not covered").

```bash
python -m evaluation.grader_labels export   # excerpts per question → data/grader_labels.jsonl (no LLM)
# set "label" to correct | ambiguous | none on each line (the grader's verdict is not shown)
python -m evaluation.grader_labels score    # grade the same excerpts, print agreement + confusion matrix
python -m evaluation.grader_labels score --set prompt_version=v1   # compare prompt versions
```

Scoring re-grades the stored excerpts, so labels stay valid after a re-ingest. A
re-export keeps your labels for questions whose excerpts did not change. The file holds
book text, so it lives in the gitignored `data/` folder.

### Tuning the semantic cache

The cache embeds the standalone question and asks a small Qdrant collection
(`semantic_cache`) for the nearest cached question in the same scope: the same index
version (which covers the prompt version, generation model, embedder and point count) and
the same filters. Answers live in Redis with a TTL. A neighbour at or above
`SEMANTIC_CACHE_THRESHOLD` is only a candidate: near-exact repeats
(`SEMANTIC_CACHE_EXACT_THRESHOLD`) hit at once, anything else needs one fast-model check
that both questions share one answer. Embedding similarity alone puts "field-level" and
"form-level validation" at 0.97, so a threshold by itself either serves wrong answers or
almost never hits. Only confident answers are cached; refusals, low-confidence answers and
anything degraded by a provider error never are. Qdrant or Redis failures are a miss.

```bash
python -m evaluation.cache_threshold            # similarity only: free, embedding model only
python -m evaluation.cache_threshold --verify   # + the LLM check: what the pipeline serves
```

`evaluation/cache_pairs.jsonl` holds paraphrase pairs (`"same": true`) and different
questions on the same topic (`"same": false`). The report gives the hit rate and the
false-hit rate per threshold and recommends the lowest threshold with no false hits.
Each query log record has `cache_similarity` and `cache_match` (`exact`, `verified`,
`rejected`, `failed`).

## Development

```bash
pytest -q                                          # tests (SQLite stands in for Postgres)
ruff check .                                       # lint + import order
black --line-length 100 app pipeline tests evaluation ui libs
```

CI runs all three on every push and pull request, plus the eval regression gate.
