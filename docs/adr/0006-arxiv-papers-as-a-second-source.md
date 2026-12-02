# ADR-0006: arXiv papers as a second source, in two tiers

- **Status:** accepted
- **Date:** 2026-12-01

## Context

TASKLIST 1.6 adds research papers next to the books. It sets these requirements:

- fetch papers by id (a reading list) and by category or query within a date window;
- keep metadata and abstract for every paper fetched;
- index full text only for papers added to the library;
- dedupe on arXiv id and version, and store each paper's license;
- keep references out of the chunks, but keep them as metadata for Phase 3 co-citation;
- support `source_type`, `published_after` and "latest N papers" filters;
- cite papers as `arXiv:XXXX.XXXXX §3.2 p.5`.

Embedding is the expensive step: about an hour of CPU per 1,000 pages. A cs.LG day
brings a few hundred new papers. Their full text cannot all be embedded, but their
abstracts are the candidate pool Phase 3 ranks.

## Options

1. **Atom search API for metadata, OAI-PMH for the license.**
   - For: the search API handles ids, categories, free-text queries and submission-date
     windows in one place.
   - Against: it does not return the license, so each library paper needs one extra
     OAI-PMH `GetRecord` request.
2. **OAI-PMH for everything.**
   - For: it returns the license and is arXiv's bulk-harvest interface.
   - Against: it filters by metadata-change date, not submission date. It has no
     free-text query, and its record formats differ from the search API's.
3. **A third-party client library (`arxiv` on PyPI).**
   - Against: it wraps the same Atom API. It also brings its own throttling and retries,
     which we would have to keep in line with arXiv's terms ourselves.

## Decision

Option 1.

### Fetching (`pipeline/sources/arxiv_source.py`)

- **Throttling.** Every request goes through one `Throttle`, PDF downloads included. It
  allows at most one request per `ARXIV_REQUEST_INTERVAL_SECONDS` (3 s, arXiv's terms) on a
  single connection.
- **Retries.** A 429 or 5xx answer waits for the server's `Retry-After`, then tries again.

### Two tiers (`pipeline/papers.py`)

- **The catalog.** `--category/--query` writes metadata and abstract into the Postgres
  `papers` table, one row per (arxiv_id, version).
  - Re-fetching updates the row, so a daily cron run can overlap the previous one by
    `ARXIV_SYNC_DAYS`. That overlap catches papers arXiv announces a day or two after
    submission.
  - Nothing is embedded at this tier.
- **The library.** `--ids` fetches the license and the PDF, then ingests the full text into
  the serving build.
  - The PDF is saved as `data/papers/<id>v<N>.pdf` with its metadata in
    `<id>v<N>.json` beside it, so an index rebuild can re-ingest the paper without
    arXiv.
  - A version that is already in the build is skipped.
  - A new version replaces the old one's chunks, matched on arxiv_id.
  - The paper's `papers` row gets its source, license, references and cited arXiv ids.

### Contract v2 (`rag_core.chunk`, `CHUNK_SCHEMA_VERSION = 2`)

- **New fields on every chunk.** `schema_version`, `source_type`, `source_id` (book:
  `book:<sha256 prefix>`; paper: `arxiv:<id>v<N>`), `prev_chunk_id`, `next_chunk_id` and
  `index_version`.
- **Paper fields.** `arxiv_id`, `authors`, `published_at`, `categories` and `license`.
- **Title.** `book` stays the document's title for both kinds, so the existing
  filters, facets and the router work for papers unchanged.
- **Defaults.** New fields have defaults, so a v1 payload still loads and an old build
  can still serve after a rollback.

### Paper structure (`parse_paper_structure`)

- **Headings.** They come from the outline when the PDF has one, else from bold or larger
  numbered lines.
- **Section numbers.** Each section takes its printed number ("3.2 Attention"). An outline
  heading first printed as a figure label is moved to the numbered heading.
- **Abstract.** The abstract from arXiv replaces the front matter.
- **References.** The reference list runs from the "References" heading to the next
  heading. It is cut from the text and parsed into entries; an appendix after it is
  indexed.

### Retrieval and citations

- **Filters.**
  - `source_type=book` matches "not a paper", because v1 chunks have no type.
  - `published_after` is a datetime range on `published_at`.
  - `latest_papers=N` resolves to the N newest arxiv_ids with one grouped Qdrant query
    ordered by `published_at`. The search is then limited to them.
- **Citations.** A paper cites as `arXiv:1706.03762 §3.2 p.5`. The prompt header names
  the paper, its first author and its year.

## Consequences

- **Every build has to be rebuilt.** Ingest now refuses to add v2 chunks to a v1 build.
  `python -m pipeline.index_registry build` re-embeds the books into a v2 build; compare
  it on eval, then promote it. Papers can be added only after that.
- **The catalog needs Postgres.** Adding papers to the library works without it, but
  their references then go unrecorded.
- **"Latest N" needs payload indexes on the server.** The grouped query uses indexes on
  `arxiv_id` and `published_at`, which v2 builds create. On a v1 build that filter fails
  (503); the other filters work.
- **The prompts still say "books".** The source header tells the model it is reading a
  paper. Rewording the prompt to "books and papers" would be a v3 prompt and goes
  through the eval gate.
- **Parsing is heuristic.**
  - It was checked on two LaTeX papers (1706.03762, 2005.11401) and on synthetic
    layouts in the tests.
  - Scanned papers and unusual templates may lose section numbers; their citations then
    name the section title instead of §N.
  - A reference list without a heading stays in the chunks.
- **Scheduling.** The daily sync runs from cron or Windows Task Scheduler for now
  (`make arxiv-sync`), and moves to Airflow in Phase 4.
