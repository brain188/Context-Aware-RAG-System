"""Readers' feedback joined to the queries it judges.

Reads the feedback table joined to query_logs on request_id: each verdict with
the question, how it was answered, and the citation the reader opened. The
JSONL export is the training data for Phase 3 (ranking) and Phase 4
(fine-tuning): one line per verdict with the full query record it refers to.

Usage:
    python -m evaluation.feedback_report                          # 30 newest, as a table
    python -m evaluation.feedback_report --rating down --limit 100
    python -m evaluation.feedback_report --since 2026-12-01 --jsonl data/feedback.jsonl

The same join as plain SQL (psql):
    SELECT f.created_at, f.rating, f.comment, f.chunk_id, q.question, q.status, q.answer
    FROM feedback f LEFT JOIN query_logs q ON q.request_id = f.request_id
    ORDER BY f.created_at DESC;
"""

import argparse
import asyncio
import json
import sys
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db.engine import create_database
from app.db.orm import Feedback, QueryLog
from app.db.repositories import FeedbackRepository

_QUESTION_WIDTH = 60
_RATINGS = {"up": 1, "down": -1}


def training_example(feedback: Feedback, query: QueryLog | None) -> dict[str, Any]:
    """One JSONL line: the verdict and the query record it judges (None if not logged)."""
    example: dict[str, Any] = {
        "feedback_id": feedback.id,
        "created_at": feedback.created_at.isoformat(),
        "request_id": feedback.request_id,
        "rating": feedback.rating,
        "comment": feedback.comment,
        "clicked_chunk_id": feedback.chunk_id,
        "query": None,
    }
    if query is not None:
        example["query"] = {
            "created_at": query.created_at.isoformat(),
            "question": query.question,
            "standalone_question": query.standalone_question,
            "search_query": query.search_query,
            "filters": query.filters,
            "status": query.status,
            "grade": query.grade,
            "top_score": query.top_score,
            "answer": query.answer,
            "citations": query.citations,
            "reranked": query.reranked,
            "context_chunks": query.context_chunks,
            "cache_hit": query.cache_hit,
            "index_collection": query.index_collection,
            "index_version": query.index_version,
            "prompt_version": query.prompt_version,
            "model": query.model,
        }
    return example


def table_line(feedback: Feedback, query: QueryLog | None) -> str:
    verdict = "up" if feedback.rating == 1 else "down"
    if query is None:
        status, question = "(not logged)", feedback.request_id
    else:
        status, question = query.status, (query.standalone_question or query.question)
    question = question.replace("\n", " ")
    if len(question) > _QUESTION_WIDTH:
        question = question[: _QUESTION_WIDTH - 3] + "..."  # ASCII: Windows consoles are cp1252
    opened = "cite" if feedback.chunk_id else "-"
    line = (
        f"{feedback.created_at:%Y-%m-%d %H:%M}  {verdict:<4}  {status:<14} {opened:<4}  {question}"
    )
    if feedback.comment:
        comment = feedback.comment.replace("\n", " ")[:_QUESTION_WIDTH]
        line += f"\n{'':>24}comment: {comment}"
    return line


async def _main(limit: int, rating: int | None, since: date | None, jsonl: Path | None) -> int:
    database = create_database(get_settings())
    if database is None:
        print("DATABASE_URL is not set (infra/.env); there is no feedback table to read.")
        return 1
    start = datetime.combine(since, time.min, tzinfo=timezone.utc) if since else None
    try:
        rows = await FeedbackRepository(database.sessions).with_queries(
            limit=limit, rating=rating, since=start
        )
    finally:
        await database.aclose()
    if not rows:
        print("No feedback yet. POST /api/feedback with an answer's request_id to add some.")
        return 0
    print(f"{'given':<16}  {'fb':<4}  {'status':<14} {'open':<4}  question")
    for feedback, query in rows:
        print(table_line(feedback, query))
    missing = sum(1 for _, query in rows if query is None)
    if missing:
        print(f"\n{missing} verdict(s) refer to queries with no query_logs row.")
    if jsonl is not None:
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        with jsonl.open("w", encoding="utf-8") as out:
            for feedback, query in rows:
                out.write(json.dumps(training_example(feedback, query), ensure_ascii=False))
                out.write("\n")
        print(f"\nWrote {len(rows)} examples to {jsonl}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, default=30, help="rows to show (default 30)")
    parser.add_argument("--rating", choices=sorted(_RATINGS), help="only up or only down")
    parser.add_argument("--since", type=date.fromisoformat, help="given on or after YYYY-MM-DD")
    parser.add_argument("--jsonl", type=Path, help="also write the rows as training examples")
    args = parser.parse_args(argv)
    rating = _RATINGS[args.rating] if args.rating else None
    return asyncio.run(_main(args.limit, rating, args.since, args.jsonl))


if __name__ == "__main__":
    sys.exit(main())
