"""Contracts shared by the API (app/), the ingestion pipeline and its worker (pipeline/).

- chunk: what a chunk is (Chunk, ChunkMetadata), as stored in the vector index.
- jobs: what an ingest job is (request, status, Redis keys), as queued by the API
  and run by the worker.
- papers: what the library knows about an arXiv paper (PaperMetadata).

Each contract carries a schema version; a change to one needs a migration note
(and, for chunks, a new index build). Install it editable in development:
`pip install -e libs/rag_core`.
"""
