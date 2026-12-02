"""Alembic migrations: they apply, they reverse, and they match app/db/orm.py.

Runs on SQLite. The column types are portable (JSON/JSONB and BIGINT/INTEGER
variants), so a drift between the ORM and the migrations shows up here too;
Postgres-only SQL is checked by rendering it (`--sql`), which needs no server.
"""

from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from app.config import Settings, normalize_database_url
from app.db.orm import Base

_ROOT = Path(__file__).resolve().parent.parent
TABLES = {"sources", "papers", "ingestion_runs", "index_versions", "query_logs", "feedback"}


def _config(url: str) -> Config:
    config = Config(str(_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(_ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    return config


@pytest.fixture
def db_file(tmp_path: Path) -> Path:
    return tmp_path / "migrated.db"


def _sync_engine(db_file: Path):
    return create_engine(f"sqlite:///{db_file.as_posix()}")


def test_upgrade_creates_every_table_and_matches_the_orm(db_file: Path) -> None:
    command.upgrade(_config(f"sqlite+aiosqlite:///{db_file.as_posix()}"), "head")
    engine = _sync_engine(db_file)
    with engine.connect() as conn:
        assert TABLES <= set(inspect(conn).get_table_names())
        diff = compare_metadata(
            MigrationContext.configure(conn, opts={"compare_type": True}), Base.metadata
        )
    engine.dispose()
    assert diff == [], f"app/db/orm.py and migrations/ differ; run `make migration`: {diff}"


def test_downgrade_removes_every_table(db_file: Path) -> None:
    config = _config(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    engine = _sync_engine(db_file)
    with engine.connect() as conn:
        assert not TABLES & set(inspect(conn).get_table_names())
    engine.dispose()


def test_postgres_sql_uses_jsonb_and_bigint(capsys: pytest.CaptureFixture[str]) -> None:
    command.upgrade(_config("postgresql+asyncpg://u:p@localhost/db"), "head", sql=True)
    sql = capsys.readouterr().out
    assert "CREATE TABLE query_logs" in sql
    assert "retrieved JSONB NOT NULL" in sql and "id BIGSERIAL NOT NULL" in sql


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("postgres://u:p@h:5432/db", "postgresql+asyncpg://u:p@h:5432/db"),
        ("postgresql://u:p@h/db", "postgresql+asyncpg://u:p@h/db"),
        ("postgresql+asyncpg://u:p@h/db", "postgresql+asyncpg://u:p@h/db"),
        ("sqlite+aiosqlite:///x.db", "sqlite+aiosqlite:///x.db"),
    ],
)
def test_plain_postgres_urls_get_the_async_driver(given: str, expected: str) -> None:
    assert normalize_database_url(given) == expected


def test_blank_database_url_means_no_store() -> None:
    settings = Settings(_env_file=None, gemini_api_key="k", database_url="")
    assert settings.database_url is None
    assert Settings(
        _env_file=None, gemini_api_key="k", database_url="postgres://h/db"
    ).database_url == ("postgresql+asyncpg://h/db")
