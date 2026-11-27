"""List the logged queries most worth turning into eval questions.

Reads the query_logs table: thumbs-down first, then "not covered",
then "low confidence", then the lowest top rerank score. See
QueryLogRepository.worst() for the exact order, and docs/adr/0003 for the same
query as plain SQL.

Usage:
    python -m evaluation.worst_queries                    # 20 worst, as a table
    python -m evaluation.worst_queries --limit 50 --jsonl data/eval_candidates.jsonl

The JSONL export holds candidates, not eval questions: each needs an expected
answer and source written by hand before it goes into eval_questions.jsonl.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.db.engine import create_database
from app.db.orm import QueryLog
from app.db.repositories import QueryLogRepository

_QUESTION_WIDTH = 70


def _candidate(row: QueryLog, rating: int | None) -> dict[str, object]:
    return {
        "request_id": row.request_id,
        "created_at": row.created_at.isoformat(),
        "question": row.standalone_question or row.question,
        "status": row.status,
        "grade": row.grade,
        "top_score": row.top_score,
        "feedback": rating,
        "index_version": row.index_version,
    }


def _table_line(row: QueryLog, rating: int | None) -> str:
    feedback = {1: "up", -1: "down"}.get(rating, "-")
    score = f"{row.top_score:.3f}" if row.top_score is not None else "  -  "
    question = (row.standalone_question or row.question).replace("\n", " ")
    if len(question) > _QUESTION_WIDTH:
        question = question[: _QUESTION_WIDTH - 3] + "..."  # ASCII: Windows consoles are cp1252
    return (
        f"{row.created_at:%Y-%m-%d %H:%M}  {row.status:<14} {score:>6}  {feedback:<4}  {question}"
    )


async def _main(limit: int, jsonl: Path | None) -> int:
    database = create_database(get_settings())
    if database is None:
        print("DATABASE_URL is not set (infra/.env); there is no query_logs table to read.")
        return 1
    try:
        rows = await QueryLogRepository(database.sessions).worst(limit)
    finally:
        await database.aclose()
    if not rows:
        print("No answered, low-confidence or not-covered queries logged yet.")
        return 0
    print(f"{'logged':<16}  {'status':<14} {'score':>6}  {'fb':<4}  question")
    for row, rating in rows:
        print(_table_line(row, rating))
    if jsonl is not None:
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        with jsonl.open("w", encoding="utf-8") as out:
            for row, rating in rows:
                out.write(json.dumps(_candidate(row, rating), ensure_ascii=False) + "\n")
        print(f"\nWrote {len(rows)} candidates to {jsonl}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, default=20, help="rows to show (default 20)")
    parser.add_argument("--jsonl", type=Path, help="also write them here, one per line")
    args = parser.parse_args(argv)
    return asyncio.run(_main(args.limit, args.jsonl))


if __name__ == "__main__":
    sys.exit(main())
