# ADR-0004: Index builds as separate collections behind a Qdrant alias

- **Status:** accepted
- **Date:** 2026-11-30

## Context

The index was one collection, `rag_chunks`, and every ingest wrote into it in place. Any
change that alters every chunk forced a full re-ingest into that same collection:

- a chunk size;
- the embedder;
- the chunker's behaviour (as 1.2.5 did).

During that re-ingest the API served a mix of old and new chunks, and there was no way
to compare the new index on the eval before users saw it, or to go back. TASKLIST 1.4
asks for a rebuild with a new chunk size that can be compared, promoted and rolled back
without downtime. Two things are already in place:

- The collection already records its embedder and BM25 tokenizer (ADR-0002, 1.2.4).
- The semantic cache keys on an index version string, so cached answers must not
  outlive the index they came from.

## Options

1. **Re-ingest in place, book by book.**
   - Against: what we had. Mixed chunks while it runs, and no comparison or rollback.
2. **One collection, with a `build` payload field filtered on every query.**
   - For: no alias handling.
   - Against: every query and payload index carries the filter; a build cannot change
     the vector size (new embedder); and deleting an old build is a slow point delete.
3. **One collection per build, the app querying an alias; Qdrant's metadata is the registry.**
4. **As 3, with Postgres as the registry.**
   - Against: the pipeline and the app would depend on Postgres being up to know which
     build is live, while the alias already answers that atomically.

## Decision

Option 3. Builds are collections named `QDRANT_COLLECTION_PREFIX` + N (`chunks_v1`,
`chunks_v2`, ...). `QDRANT_COLLECTION` (`chunks_active`) is an alias, and promotion is one
`update_collection_aliases` request (delete the alias, create it on the new build), which
Qdrant applies atomically. Each build records itself in its collection metadata:

- the embedder, BM25 and chunking stamps (chunk sizes and `CHUNK_SCHEMA_VERSION`);
- its status;
- its books with file hashes;
- a corpus manifest hash and a chunking config hash;
- when it was created and promoted, and the build it replaced.

That record travels with the vectors, and Qdrant is the only thing that must be up.
Postgres `index_versions` mirrors it when configured, so query rows (which now record
`index_collection`) can be joined to their build. A database outage skips the mirror.

Details:

- **Ingesting one book** writes into the build behind the alias. Ingest refuses when that
  build's recorded chunking or embedder differs from the configuration; the fix is a new
  build.
- **`build`** re-ingests the serving build's books (same files, same titles) with `--set`
  overrides into the next build. The alias does not move.
- **`promote`** refuses a build that is not ready, is empty, was made with an embedder
  other than the configured one, or lacks a book the serving build has. `--force`
  overrides it.
- **`rollback`** follows the `promoted_from` link.
- **`adopt`** puts an existing unversioned collection behind the alias with no copy. This
  is how the live `rag_chunks` index joins the scheme.
- **The index version string** the cache and query log use is
  `<build>-<settings fingerprint>-<point count>`. The app resolves the alias on every query,
  in parallel with the point count, so a promotion changes the cache scope at once.
- **Collection-level calls** (info, metadata) resolve the alias first. The Qdrant docs
  promise alias redirection for point operations but are less clear for collection info.

## Consequences

- **Comparing builds needs no new tooling:** `run_eval --set qdrant_collection=chunks_v2`
  queries the new build directly, before promotion.
- **Disk:** each kept build uses its own space (~10 MB per 450 chunks here). `drop` removes
  one, but not the serving build, and not its rollback target without `--force`.
- **Embedder changes:** a build with a new embedder can be promoted only once infra/.env
  names that embedder. The API checks its embedder at startup, so it needs a restart.
- **Downtime:** none for the app. The API has no write path that bypasses the alias.
- **Concurrent ingests:** a single-book ingest that runs while a build is in progress goes
  to the serving build, not the new one. `promote` then refuses the new build because it
  lacks that book; rebuild, or pass `--force` knowingly.
- **Tests:** `tests/test_index_registry.py` covers build, promote, rollback, adopt, drop and
  the Postgres mirror on local-mode Qdrant, which implements aliases. The live server's
  alias swap is the same documented call, but it has not been exercised in CI.
- **Reverting this decision:** point `QDRANT_COLLECTION` back at a plain collection name.
  Unversioned collections still work, and the app logs that they are unversioned.
