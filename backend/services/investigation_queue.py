"""SQLite-backed investigation queue with recoverable worker leases."""

from datetime import datetime, timedelta, timezone
import threading
import uuid

from sqlalchemy import update
from sqlalchemy.orm import Session

from backend.database import session_scope
from backend.models.db_models import AgentResult, Investigation, InvestigationJob
from backend.orchestrator.investigation_orchestrator import InvestigationOrchestrator
from backend.utils.logging_utils import get_logger


logger = get_logger(__name__)
LEASE_SECONDS = 30
HEARTBEAT_SECONDS = 10


def enqueue_investigation(investigation_id: str) -> str:
    """Create or requeue a durable investigation job; return its current queue status."""
    with session_scope() as db:
        if not db.query(Investigation).filter_by(id=investigation_id).first():
            raise ValueError(f"Investigation {investigation_id} does not exist.")

        job = db.query(InvestigationJob).filter_by(investigation_id=investigation_id).first()
        if job is None:
            db.add(InvestigationJob(investigation_id=investigation_id, status="queued"))
            return "queued"
        if job.status in {"queued", "running"}:
            return job.status

        job.status = "queued"
        job.lease_owner = None
        job.lease_expires_at = None
        job.last_error = None
        job.started_at = None
        job.completed_at = None
        return job.status


class InvestigationJobWorker:
    """Single-threaded local worker; leases allow stale work to resume after a process crash."""

    def __init__(self) -> None:
        self.worker_id = str(uuid.uuid4())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._recover_untracked_investigations()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="truthtrace-investigation-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            job_id = self._claim_next()
            if job_id is None:
                self._stop_event.wait(1)
                continue
            self._process(job_id)

    def _claim_next(self) -> int | None:
        now = datetime.now(timezone.utc)
        with session_scope() as db:
            expired_jobs = (
                db.query(InvestigationJob.id, InvestigationJob.investigation_id)
                .filter(
                    InvestigationJob.status == "running",
                    InvestigationJob.lease_expires_at < now,
                )
                .all()
            )
            for job_id, investigation_id in expired_jobs:
                recovered = db.execute(
                    update(InvestigationJob)
                    .where(
                        InvestigationJob.id == job_id,
                        InvestigationJob.status == "running",
                        InvestigationJob.lease_expires_at < now,
                    )
                    .values(
                        status="queued",
                        lease_owner=None,
                        lease_expires_at=None,
                        started_at=None,
                    )
                )
                if recovered.rowcount != 1:
                    continue
                inv = db.query(Investigation).filter_by(id=investigation_id).first()
                if inv and inv.status == "running":
                    inv.status = "pending"
                db.query(AgentResult).filter_by(
                    investigation_id=investigation_id,
                    status="running",
                ).update(
                    {
                        AgentResult.status: "pending",
                        AgentResult.error_message: "Worker restarted before this module completed.",
                    },
                    synchronize_session=False,
                )

            db.flush()
            job = (
                db.query(InvestigationJob)
                .filter_by(status="queued")
                .order_by(InvestigationJob.created_at, InvestigationJob.id)
                .first()
            )
            if not job:
                return None

            result = db.execute(
                update(InvestigationJob)
                .where(
                    InvestigationJob.id == job.id,
                    InvestigationJob.status == "queued",
                )
                .values(
                    status="running",
                    attempt_count=InvestigationJob.attempt_count + 1,
                    lease_owner=self.worker_id,
                    lease_expires_at=now + timedelta(seconds=LEASE_SECONDS),
                    started_at=now,
                    last_error=None,
                )
            )
            return job.id if result.rowcount == 1 else None

    @staticmethod
    def _recover_untracked_investigations() -> None:
        """Queue pre-worker pending/running investigations, including older app versions."""
        with session_scope() as db:
            investigations = (
                db.query(Investigation)
                .filter(Investigation.status.in_(("pending", "running")))
                .all()
            )
            for inv in investigations:
                job = db.query(InvestigationJob).filter_by(investigation_id=inv.id).first()
                if job:
                    continue
                db.add(InvestigationJob(investigation_id=inv.id, status="queued"))
                inv.status = "pending"
                inv.error_message = None
                db.query(AgentResult).filter_by(investigation_id=inv.id).update(
                    {
                        AgentResult.status: "pending",
                        AgentResult.error_message: None,
                    },
                    synchronize_session=False,
                )

    def _process(self, job_id: int) -> None:
        heartbeat_stop = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat_loop,
            args=(job_id, heartbeat_stop),
            name=f"truthtrace-job-heartbeat-{job_id}",
            daemon=True,
        )
        heartbeat.start()
        try:
            with session_scope() as db:
                job = db.query(InvestigationJob).filter_by(id=job_id).first()
                if not job or job.lease_owner != self.worker_id:
                    return
                investigation_id = job.investigation_id

            InvestigationOrchestrator().run_investigation(investigation_id)

            with session_scope() as db:
                job = db.query(InvestigationJob).filter_by(id=job_id).first()
                inv = db.query(Investigation).filter_by(id=investigation_id).first()
                if not job:
                    return
                if inv and inv.status in {"completed", "partially_completed", "failed"}:
                    job.status = "completed"
                    job.completed_at = datetime.now(timezone.utc)
                    job.lease_owner = None
                    job.lease_expires_at = None
                else:
                    self._mark_failed(
                        db,
                        job,
                        inv,
                        "Investigation orchestration ended without a terminal status.",
                    )
        except Exception as exc:
            logger.exception("Investigation job %s failed.", job_id)
            with session_scope() as db:
                job = db.query(InvestigationJob).filter_by(id=job_id).first()
                inv = db.query(Investigation).filter_by(id=job.investigation_id).first() if job else None
                if job:
                    self._mark_failed(db, job, inv, str(exc))
        finally:
            heartbeat_stop.set()
            heartbeat.join(timeout=1)

    def _heartbeat_loop(self, job_id: int, stop_event: threading.Event) -> None:
        while not stop_event.wait(HEARTBEAT_SECONDS):
            try:
                with session_scope() as db:
                    db.execute(
                        update(InvestigationJob)
                        .where(
                            InvestigationJob.id == job_id,
                            InvestigationJob.lease_owner == self.worker_id,
                            InvestigationJob.status == "running",
                        )
                        .values(
                            lease_expires_at=datetime.now(timezone.utc)
                            + timedelta(seconds=LEASE_SECONDS)
                        )
                    )
            except Exception:
                logger.exception("Could not renew lease for investigation job %s.", job_id)

    @staticmethod
    def _mark_failed(db: Session, job: InvestigationJob, inv: Investigation | None, error: str) -> None:
        now = datetime.now(timezone.utc)
        job.status = "failed"
        job.last_error = error[:2000]
        job.completed_at = now
        job.lease_owner = None
        job.lease_expires_at = None
        if inv:
            inv.status = "failed"
            inv.error_message = error[:2000]
            inv.completed_at = now
