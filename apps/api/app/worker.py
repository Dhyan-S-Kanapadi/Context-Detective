"""Durable PostgreSQL job worker; runners never fabricate verification output."""
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update

from .models import Investigation, Job


class DefaultRunner:
    def run(self, investigation_id):
        return None, {"code": "pipeline_not_implemented", "message": "Processing is not available yet."}


def claim_job(session, lease_seconds: int = 60, max_attempts: int = 3):
    now = datetime.now(timezone.utc)
    job = session.execute(select(Job).where(Job.state == "queued", Job.attempt < max_attempts).with_for_update(skip_locked=True).limit(1)).scalar_one_or_none()
    if job is None:
        job = session.execute(select(Job).where(Job.state == "running", Job.lease_expires_at < now, Job.attempt < max_attempts).with_for_update(skip_locked=True).limit(1)).scalar_one_or_none()
    if job is None:
        return None
    job.state, job.attempt = "running", job.attempt + 1
    job.lease_token, job.lease_expires_at = secrets.token_hex(16), now + timedelta(seconds=lease_seconds)
    investigation = session.get(Investigation, job.investigation_id)
    investigation.status, investigation.stage = "running", "extracting"
    session.commit()
    return job.investigation_id, job.lease_token, job.attempt


def finish_job(session, investigation_id, token: str, report, error) -> bool:
    job = session.get(Job, investigation_id)
    if job is None or job.lease_token != token:
        return False
    investigation = session.get(Investigation, investigation_id)
    job.state, job.lease_token, job.lease_expires_at = "finished", None, None
    investigation.stage = None
    if error:
        investigation.status, investigation.error, investigation.report = "failed", error, None
    else:
        investigation.status, investigation.report, investigation.error = "completed", report, None
    session.commit()
    return True
