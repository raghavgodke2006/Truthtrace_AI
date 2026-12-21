"""SQLAlchemy database configuration, initialization, and backup support."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all TruthTrace AI database models."""


def _build_engine(database_url: str):
    connect_args = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    eng = create_engine(database_url, connect_args=connect_args, future=True)

    if database_url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    return eng


settings = get_settings()
engine = _build_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context manager for background tasks and orchestrator workers."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Create tables and ensure a default local investigator user exists."""
    from backend.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _migrate_legacy_analyzer_table()
    with session_scope() as db:
        default_user = db.query(db_models.User).filter_by(username="local_analyst").first()
        if not default_user:
            db.add(
                db_models.User(
                    username="local_analyst",
                    display_name="Local Forensic Analyst",
                    role="analyst",
                    is_active=True,
                )
            )


def _migrate_legacy_analyzer_table() -> None:
    """Restore analyzer_results rows back into agent_results if present, keeping Module display names."""
    with engine.begin() as conn:
        analyzer_exists = conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' AND name='analyzer_results'")
        ).fetchone()
        if not analyzer_exists:
            return
        agent_count = conn.execute(text("SELECT COUNT(*) FROM agent_results")).scalar() or 0
        if agent_count == 0:
            conn.execute(
                text(
                    """
                    INSERT INTO agent_results (
                        id, investigation_id, agent_name, display_name, status,
                        confidence_level, summary, output_json, logs, error_message,
                        attempts, started_at, completed_at, duration_ms
                    )
                    SELECT
                        id,
                        investigation_id,
                        analyzer_name,
                        display_name,
                        status,
                        confidence_level,
                        summary,
                        output_json,
                        logs,
                        error_message,
                        attempts,
                        started_at,
                        completed_at,
                        duration_ms
                    FROM analyzer_results
                    """
                )
            )
        conn.execute(text("DROP TABLE analyzer_results"))


def create_database_backup(backup_dir: Path | None = None) -> Path:
    """Create a consistent online SQLite backup copy."""
    cfg = get_settings()
    target_dir = backup_dir or cfg.backups_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    if engine.url.get_backend_name() != "sqlite" or not engine.url.database or engine.url.database == ":memory:":
        raise RuntimeError("Database backup helper supports file-backed SQLite databases only.")

    src_path = Path(engine.url.database)
    if not src_path.is_absolute():
        src_path = (cfg.base_dir / src_path).resolve()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest_path = target_dir / f"truthtrace_backup_{timestamp}.db"

    src_conn = sqlite3.connect(str(src_path))
    dest_conn = sqlite3.connect(str(dest_path))
    try:
        src_conn.backup(dest_conn)
    finally:
        dest_conn.close()
        src_conn.close()

    return dest_path
