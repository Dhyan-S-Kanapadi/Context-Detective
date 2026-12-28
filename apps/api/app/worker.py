"""Durable PostgreSQL job worker; runners never fabricate verification output."""
import secrets
from pathlib import Path
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, func, or_, select, update

from .models import EvidenceArtifact, Investigation, Job, UploadedAsset


class DefaultRunner:
    def __init__(self, factory=None, provider=None, upload_directory=None, discovery=None, evidence_store=None, use_image_query=False, image_discovery=None):
        self.factory = factory
        self.provider = provider
        self.upload_directory = upload_directory
        self.discovery = discovery
        self.evidence_store = evidence_store
        self.use_image_query = use_image_query
        self.image_discovery = image_discovery

    def run(self, investigation_id, lease_token=None):
        if self.factory and self.provider and self.upload_directory and lease_token:
            self._prepare_and_retrieve(investigation_id, lease_token)
        return None, {"code": "pipeline_not_implemented", "message": "Processing is not available yet."}

    def _prepare_and_retrieve(self, investigation_id, lease_token):
        from .embeddings import validate_vector
        from .preparation import prepare_claim
        from .retrieval import retrieve_evidence

        with self.factory() as session:
            job = session.get(Job, investigation_id)
            investigation = session.get(Investigation, investigation_id)
            asset = session.execute(select(UploadedAsset).where(UploadedAsset.investigation_id == investigation_id)).scalar_one_or_none()
            if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc) or not investigation or not asset:
                return
            root = Path(self.upload_directory).resolve()
            image_path = (root / asset.storage_key).resolve()
            if root not in image_path.parents or not image_path.is_file():
                raise ValueError("uploaded image storage reference is invalid")
            owner, claim, timezone_name, created_at, sha = investigation.owner_scope, investigation.claim, investigation.timezone, investigation.created_at, asset.sha256
        prepared = prepare_claim(claim, str(image_path), sha, created_at, timezone_name)
        segments = self.provider.segment_text(prepared.claim.normalized_claim)
        vectors = []
        for start in range(0, len(segments), 16):
            batch = segments[start:start + 16]
            encoded = self.provider.embed_texts(batch)
            if len(encoded) != len(batch):
                raise ValueError("embedding provider returned an incomplete batch")
            vectors.extend(validate_vector(row, self.provider.identity.dimension) for row in encoded)
        if not vectors:
            raise ValueError("claim contains no embedding segments")
        vector = validate_vector([sum(row[index] for row in vectors) for index in range(self.provider.identity.dimension)], self.provider.identity.dimension)
        image_vector = None
        if self.use_image_query:
            encoded_images = self.provider.embed_images([str(image_path)])
            if len(encoded_images) != 1:
                raise ValueError("embedding provider returned an incomplete image batch")
            image_vector = validate_vector(encoded_images[0], self.provider.identity.dimension)
        with self.factory.begin() as session:
            job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
            if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                return
            hits = retrieve_evidence(session, owner_scope=owner, identity=self.provider.identity, query_vector=vector, query_text=prepared.claim.normalized_claim, query_image_vector=image_vector)
            session.add(EvidenceArtifact(investigation_id=investigation_id, kind="stored_retrieval", payload={"candidates": [{"source_id": str(hit.source_id), "passage_id": str(hit.passage_id) if hit.passage_id else None, "image_id": str(hit.image_id) if hit.image_id else None, "score": hit.score} for hit in hits], "limitations": ["Similarity is not verification.", "Long-claim segment vectors are averaged."] if len(segments) > 1 else ["Similarity is not verification."]}))
        discovery_tasks = []
        if self.discovery is not None:
            discovery_tasks.append((self.discovery, (prepared.claim.original_claim, owner, investigation_id, lease_token), "web_discovery", "web_retrieval"))
        if self.image_discovery is not None:
            discovery_tasks.append((self.image_discovery, (owner, investigation_id, lease_token), "image_discovery", "image_web_retrieval"))
        for discovery, args, outcome_kind, retrieval_kind in discovery_tasks:
            from .web_discovery import DiscoveryUnavailable
            try:
                discovered = discovery(*args)
            except DiscoveryUnavailable:
                with self.factory.begin() as session:
                    job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
                    if job and job.state == "running" and job.lease_token == lease_token and job.lease_expires_at and job.lease_expires_at > datetime.now(timezone.utc):
                        session.add(EvidenceArtifact(investigation_id=investigation_id, kind=outcome_kind, payload={"status": "provider_unavailable"}))
                continue
            if discovered is not None:
                with self.factory.begin() as session:
                    job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
                    if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                        return
                    session.add(EvidenceArtifact(investigation_id=investigation_id, kind=outcome_kind, payload={"accepted": len(discovered.source_ids), "rejected": discovered.rejected, "unchanged": discovered.unchanged, "budget_exhausted": discovered.budget_exhausted}))
            if discovered and discovered.source_ids and self.evidence_store:
                from .embeddings import embed_source
                from .models import EvidenceSource
                with self.factory() as session:
                    identities = session.execute(select(EvidenceSource.source_identity).where(EvidenceSource.id.in_(discovered.source_ids), EvidenceSource.visibility == "private", EvidenceSource.owner_scope == owner)).scalars().all()
                for identity in identities:
                    embed_source(self.factory, self.provider, self.evidence_store, identity, "private", owner, lease=(investigation_id, lease_token))
                with self.factory.begin() as session:
                    job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
                    if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                        return
                    refreshed = retrieve_evidence(session, owner_scope=owner, identity=self.provider.identity, query_vector=vector, query_text=prepared.claim.normalized_claim, query_image_vector=image_vector)
                    session.add(EvidenceArtifact(investigation_id=investigation_id, kind=retrieval_kind, payload={"candidates": [{"source_id": str(hit.source_id), "passage_id": str(hit.passage_id) if hit.passage_id else None, "image_id": str(hit.image_id) if hit.image_id else None, "score": hit.score} for hit in refreshed if hit.source_id in discovered.source_ids], "limitations": ["Web sources are untrusted; similarity is not verification."]}))


def fail_exhausted_job(session, max_attempts: int = 3, investigation_id=None) -> bool:
    """Mark one exhausted, unleased job failed without touching active leases."""
    now = datetime.now(timezone.utc)
    query = select(Job).where(Job.attempt >= max_attempts, or_(Job.state == "queued", and_(Job.state == "running", or_(Job.lease_expires_at.is_(None), Job.lease_expires_at <= now))))
    if investigation_id is not None:
        query = query.where(Job.investigation_id == investigation_id)
    job = session.execute(query.with_for_update(skip_locked=True).limit(1)).scalar_one_or_none()
    if job is None:
        return False
    investigation = session.get(Investigation, job.investigation_id)
    job.state, job.lease_token, job.lease_expires_at = "finished", None, None
    job.last_error = "worker_attempts_exhausted"
    investigation.status, investigation.stage, investigation.report = "failed", None, None
    investigation.error = {"code": "worker_attempts_exhausted", "message": "Processing stopped after repeated worker interruptions."}
    session.commit()
    return True


def claim_job(session, lease_seconds: int = 60, max_attempts: int = 3):
    fail_exhausted_job(session, max_attempts)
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


def renew_job_lease(session, investigation_id, token: str, lease_seconds: int = 60) -> bool:
    """Extend only a currently valid lease held by this worker."""
    if not 1 <= lease_seconds <= 300:
        raise ValueError("lease duration must be between 1 and 300 seconds")
    now = func.clock_timestamp()
    result = session.execute(update(Job).where(Job.investigation_id == investigation_id, Job.state == "running", Job.lease_token == token, Job.lease_expires_at > now).values(lease_expires_at=now + timedelta(seconds=lease_seconds)).returning(Job.investigation_id))
    renewed = result.scalar_one_or_none() is not None
    session.commit()
    return renewed


def finish_job(session, investigation_id, token: str, report, error) -> bool:
    job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
    if job is None or job.state != "running" or job.lease_token != token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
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
