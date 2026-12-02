"""Typed access to the metadata store, one repository per table group.

Services use these methods and never write SQL. Each method runs in its own
short transaction, and the rows it returns stay readable after it (no lazy loads).
"""

from app.db.repositories.feedback import FeedbackRepository
from app.db.repositories.index_versions import IndexVersionRepository
from app.db.repositories.papers import PaperRepository
from app.db.repositories.query_logs import QueryLogRepository
from app.db.repositories.sources import IngestionRunRepository, SourceRepository

__all__ = [
    "FeedbackRepository",
    "IndexVersionRepository",
    "IngestionRunRepository",
    "PaperRepository",
    "QueryLogRepository",
    "SourceRepository",
]
