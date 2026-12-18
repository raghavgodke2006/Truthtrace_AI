"""SQLAlchemy database configuration, initialization, and backup support."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Generator

from sqlalchemy import create_engine, event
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


def create_database_backup(backup_dir: Path | None = None) -> Path:
    """Create a consistent online SQLite backup copy."""
    cfg = get_settings()
    target_dir = backup_dir or cfg.backups_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    db_url = str(engine.url)
    if not db_url.startswith("sqlite:///"):
        raise RuntimeError("Database backup helper supports SQLite databases only.")

    src_path = Path(db_url.replace("sqlite:///", "", 1))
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
