"""Durable PostgreSQL job worker; runners never fabricate verification output."""
import secrets
from pathlib import Path
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, func, or_, select, update

from .models import EvidenceArtifact, Investigation, Job, UploadedAsset


class DefaultRunner:
    def __init__(self, factory=None, provider=None, upload_directory=None, discovery=None, evidence_store=None, use_image_query=False, image_discovery=None, context_report=False, verification_provider=None, ocr_provider=None):
        self.factory = factory
        self.provider = provider
        self.upload_directory = upload_directory
        self.discovery = discovery
        self.evidence_store = evidence_store
        self.use_image_query = use_image_query
        self.image_discovery = image_discovery
        self.context_report = context_report
        if verification_provider is not None and not context_report:
            raise ValueError("verification proposals require context reports")
        self.verification_provider = verification_provider
        self.ocr_provider = ocr_provider

    def run(self, investigation_id, lease_token=None):
        if self.factory and self.provider and self.upload_directory and lease_token:
            from .preparation import ImageIntegrityError
            try:
                report = self._prepare_and_retrieve(investigation_id, lease_token)
            except ImageIntegrityError:
                return None, {"code": "image_integrity_failed", "message": "The uploaded image could not be safely verified against its stored metadata."}
            if report is not None:
                return report, None
        return None, {"code": "pipeline_not_implemented", "message": "Processing is not available yet."}

    def _prepare_and_retrieve(self, investigation_id, lease_token):
        from .embeddings import validate_vector
        from .preparation import ImageIntegrityError, prepare_claim_image
        from .retrieval import interleave_image_context, retrieve_evidence, retrieve_image_origins

        with self.factory() as session:
            job = session.get(Job, investigation_id)
            investigation = session.get(Investigation, investigation_id)
            asset = session.execute(select(UploadedAsset).where(UploadedAsset.investigation_id == investigation_id)).scalar_one_or_none()
            if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc) or not investigation or not asset:
                return
            root = Path(self.upload_directory).resolve()
            image_path = (root / asset.storage_key).resolve()
            if root not in image_path.parents or not image_path.is_file():
                raise ImageIntegrityError("uploaded image storage reference is invalid")
            owner, claim, timezone_name, created_at, sha = investigation.owner_scope, investigation.claim, investigation.timezone, investigation.created_at, asset.sha256
            expected_size, expected_media, expected_key = asset.byte_size, asset.media_type, asset.storage_key
        ocr_result = None
        ocr_vector = None
        ocr_retrieval_status = "not_attempted"
        ocr_hits = []
        with prepare_claim_image(claim, str(image_path), sha, created_at, timezone_name,
                                 expected_byte_size=expected_size, expected_media_type=expected_media) as (prepared, decoded_image):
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
                encoded_images = self.provider.embed_images([decoded_image])
                if len(encoded_images) != 1:
                    raise ValueError("embedding provider returned an incomplete image batch")
                image_vector = validate_vector(encoded_images[0], self.provider.identity.dimension)
            if self.ocr_provider is not None:
                from .local_ocr import OcrResult, MAX_TEXT_CHARS, MAX_WORDS, MAX_PIXELS
                try:
                    candidate = self.ocr_provider.recognize(decoded_image)
                    if (not isinstance(candidate, OcrResult)
                            or candidate.status not in {"recognized", "empty", "unavailable", "timeout", "output_limit"}
                            or not isinstance(candidate.text, str) or len(candidate.text) > MAX_TEXT_CHARS
                            or len(candidate.text.split()) > MAX_WORDS
                            or (candidate.status == "recognized") != bool(candidate.text.strip())
                            or type(candidate.truncated) is not bool
                            or not isinstance(candidate.width, int) or not isinstance(candidate.height, int)
                            or min(candidate.width, candidate.height) < 0
                            or candidate.width * candidate.height > MAX_PIXELS):
                        raise ValueError("invalid OCR result")
                    ocr_result = candidate
                except Exception:
                    # No raw OCR/provider exception or private image text in logs.
                    ocr_result = OcrResult("unavailable")
                if ocr_result.status == "recognized":
                    try:
                        ocr_segments = self.provider.segment_text(ocr_result.text)
                        if not ocr_segments or len(ocr_segments) > 32:
                            raise ValueError("OCR segment budget exceeded")
                        ocr_vectors = []
                        for start in range(0, len(ocr_segments), 16):
                            batch = ocr_segments[start:start+16]
                            encoded = self.provider.embed_texts(batch)
                            if len(encoded) != len(batch):
                                raise ValueError("OCR embedding incomplete")
                            ocr_vectors.extend(validate_vector(row,self.provider.identity.dimension) for row in encoded)
                        ocr_vector = validate_vector([sum(row[index] for row in ocr_vectors)
                                                      for index in range(self.provider.identity.dimension)],
                                                     self.provider.identity.dimension)
                        ocr_retrieval_status = "ready"
                    except Exception:
                        ocr_retrieval_status = "unavailable"
        with self.factory.begin() as session:
            job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
            if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                return
            current = session.get(Investigation, investigation_id)
            current_asset = session.execute(select(UploadedAsset).where(UploadedAsset.investigation_id == investigation_id)).scalar_one_or_none()
            if (not current or current.owner_scope != owner or current.claim != claim
                    or not current_asset or (current_asset.sha256, current_asset.byte_size, current_asset.media_type, current_asset.storage_key)
                    != (sha, expected_size, expected_media, expected_key)):
                return
            hits = retrieve_evidence(session, owner_scope=owner, identity=self.provider.identity, query_vector=vector, query_text=prepared.claim.normalized_claim, query_image_vector=image_vector)
            if job.lease_expires_at <= datetime.now(timezone.utc):
                return
            session.add(EvidenceArtifact(investigation_id=investigation_id, kind="stored_retrieval", payload={"candidates": [{"source_id": str(hit.source_id), "passage_id": str(hit.passage_id) if hit.passage_id else None, "image_id": str(hit.image_id) if hit.image_id else None, "score": hit.score} for hit in hits], "limitations": ["Similarity is not verification.", "Long-claim segment vectors are averaged."] if len(segments) > 1 else ["Similarity is not verification."]}))
            if ocr_result is not None:
                from dataclasses import asdict
                import hashlib
                payload = {"version": "verified-upload-ocr-v1", "attempt": job.attempt,
                           "upload_sha256": sha, "engine": asdict(self.ocr_provider.identity),
                           "status": ocr_result.status, "processed_width": ocr_result.width,
                           "processed_height": ocr_result.height, "truncated": ocr_result.truncated,
                           "local_retrieval_status": ocr_retrieval_status}
                if ocr_result.status == "recognized":
                    payload["text"] = ocr_result.text
                    payload["text_sha256"] = hashlib.sha256(ocr_result.text.encode("utf-8")).hexdigest()
                if ocr_vector is not None:
                    # OCR is never a replacement for the original claim or an
                    # outbound query. This is a separate local, bounded stream.
                    ocr_hits = [hit for hit in retrieve_evidence(
                        session, owner_scope=owner, identity=self.provider.identity,
                        query_vector=ocr_vector, query_text=ocr_result.text, limit=3)
                        if hit.passage_id is not None]
                    if job.lease_expires_at <= datetime.now(timezone.utc):
                        return
                    session.add(EvidenceArtifact(investigation_id=investigation_id, kind="ocr_retrieval",
                        payload={"version": "ocr-context-v1", "attempt": job.attempt, "upload_sha256": sha,
                                 "query_sha256": payload["text_sha256"],
                                 "candidates": [{"source_id": str(hit.source_id), "passage_id": str(hit.passage_id),
                                                 "score": hit.score} for hit in ocr_hits],
                                 "limitations": ["Recognized screenshot text is untrusted context only."]}))
                    payload["local_retrieval_status"] = "completed"
                session.add(EvidenceArtifact(investigation_id=investigation_id,kind="upload_ocr",payload=payload))
        current_hits = list(hits)
        discovery_unavailable = False
        discovery_incomplete = False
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
                discovery_unavailable = True
                with self.factory.begin() as session:
                    job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
                    if job and job.state == "running" and job.lease_token == lease_token and job.lease_expires_at and job.lease_expires_at > datetime.now(timezone.utc):
                        session.add(EvidenceArtifact(investigation_id=investigation_id, kind=outcome_kind, payload={"status": "provider_unavailable"}))
                continue
            if discovered is not None:
                discovery_incomplete |= discovered.budget_exhausted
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
                    current_hits.extend(hit for hit in refreshed if hit.source_id in discovered.source_ids)
                    session.add(EvidenceArtifact(investigation_id=investigation_id, kind=retrieval_kind, payload={"candidates": [{"source_id": str(hit.source_id), "passage_id": str(hit.passage_id) if hit.passage_id else None, "image_id": str(hit.image_id) if hit.image_id else None, "score": hit.score} for hit in refreshed if hit.source_id in discovered.source_ids], "limitations": ["Web sources are untrusted; similarity is not verification."]}))

        # An independent local-image stream is recorded after discovery, so
        # a strongly matching caption cannot suppress a visual-origin candidate.
        # Reuse only the embedding of the validated uploaded image snapshot.
        if image_vector is not None:
            with self.factory.begin() as session:
                job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
                if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                    return None
                current = session.get(Investigation, investigation_id)
                current_asset = session.execute(select(UploadedAsset).where(UploadedAsset.investigation_id == investigation_id)).scalar_one_or_none()
                if (not current or current.owner_scope != owner or current.claim != claim
                        or not current_asset or (current_asset.sha256, current_asset.byte_size, current_asset.media_type, current_asset.storage_key)
                        != (sha, expected_size, expected_media, expected_key)):
                    return None
                origins = retrieve_image_origins(session, owner_scope=owner, identity=self.provider.identity,
                                                  query_image_vector=image_vector)
                if job.lease_expires_at <= datetime.now(timezone.utc):
                    return None
                identity = self.provider.identity
                session.add(EvidenceArtifact(investigation_id=investigation_id, kind="image_origin_candidates",
                            payload={"version": "image-origin-v1", "attempt": job.attempt,
                                     "model": identity.model, "revision": identity.revision,
                                     "preprocessing_version": identity.preprocessing_version,
                                     "candidates": [{"source_id": str(hit.source_id), "image_id": str(hit.image_id),
                                                     "cosine_similarity": hit.cosine_similarity} for hit in origins],
                                     "limitations": ["Image similarity is not original-byte identity or factual verification."]}))
            current_hits = interleave_image_context(current_hits, origins)

        # Preserve both primary claim and independent image-origin ranking;
        # OCR contributes at most three additional optional passage candidates.
        if ocr_hits:
            current_hits.extend(ocr_hits)
        if self.context_report:
            from .verification import build_context_report_snapshot
            from .image_provenance import image_observations
            with self.factory.begin() as session:
                job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
                if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                    return None
                investigation = session.get(Investigation, investigation_id)
                asset = session.execute(select(UploadedAsset).where(UploadedAsset.investigation_id == investigation_id)).scalar_one_or_none()
                if (not investigation or investigation.owner_scope != owner or investigation.claim != claim
                        or not asset or (asset.sha256, asset.byte_size, asset.media_type, asset.storage_key)
                        != (sha, expected_size, expected_media, expected_key)):
                    return None
                report, snapshot = build_context_report_snapshot(
                    session, owner_scope=owner, hits=current_hits,
                    discovery_unavailable=discovery_unavailable,
                    discovery_incomplete=discovery_incomplete, image_origin_used=image_vector is not None,
                    evidence_store=self.evidence_store, upload_sha256=sha,
                    ocr_status=ocr_result.status if ocr_result else None,
                    ocr_truncated=ocr_result.truncated if ocr_result else False)
                if job.lease_expires_at <= datetime.now(timezone.utc):
                    return None
                if self.verification_provider is None:
                    observations = image_observations(snapshot)
                    if observations:
                        session.add(EvidenceArtifact(investigation_id=investigation_id, kind="image_provenance",
                                                    payload={"version": "original-bytes-v1", "attempt": job.attempt,
                                                             "observations": observations}))
                    return report

            from .verification_proposal import VerificationInput, provider_identity, rejected, run_proposal
            # No DB transaction or job row lock is held during injected inference.
            # A proposal is internal diagnostic data, never a public verdict.
            assessment = run_proposal(self.verification_provider, VerificationInput(claim, sha, snapshot))
            with self.factory.begin() as session:
                job = session.execute(select(Job).where(Job.investigation_id == investigation_id).with_for_update()).scalar_one_or_none()
                if not job or job.state != "running" or job.lease_token != lease_token or not job.lease_expires_at or job.lease_expires_at <= datetime.now(timezone.utc):
                    return None
                investigation = session.get(Investigation, investigation_id)
                asset = session.execute(select(UploadedAsset).where(UploadedAsset.investigation_id == investigation_id)).scalar_one_or_none()
                if (not investigation or investigation.owner_scope != owner or investigation.claim != claim
                        or not asset or (asset.sha256, asset.byte_size, asset.media_type, asset.storage_key)
                        != (sha, expected_size, expected_media, expected_key)):
                    return None
                report, current_snapshot = build_context_report_snapshot(
                    session, owner_scope=owner, hits=current_hits,
                    discovery_unavailable=discovery_unavailable,
                    discovery_incomplete=discovery_incomplete, image_origin_used=image_vector is not None,
                    evidence_store=self.evidence_store, upload_sha256=sha,
                    ocr_status=ocr_result.status if ocr_result else None,
                    ocr_truncated=ocr_result.truncated if ocr_result else False)
                if job.lease_expires_at <= datetime.now(timezone.utc):
                    return None
                observations = image_observations(current_snapshot)
                if observations:
                    session.add(EvidenceArtifact(investigation_id=investigation_id, kind="image_provenance",
                                                payload={"version": "original-bytes-v1", "attempt": job.attempt,
                                                         "observations": observations}))
                if snapshot != current_snapshot:
                    assessment = rejected("evidence_snapshot_changed")
                session.add(EvidenceArtifact(investigation_id=investigation_id, kind="verification_proposal",
                                             payload={"version": "grounding-v1", "attempt": job.attempt,
                                                      "assessment": assessment,
                                                      "provider": provider_identity(self.verification_provider)}))
                return report


def fail_exhausted_job(session, max_attempts: int = 3, investigation_id=None) -> bool:
    """Mark one exhausted, unleased job failed without touching active leases."""
    now = session.scalar(select(func.clock_timestamp()))
    query = select(Job).where(Job.attempt >= max_attempts, or_(Job.state == "queued", and_(Job.state == "running", or_(Job.lease_expires_at.is_(None), Job.lease_expires_at <= now))))
    if investigation_id is not None:
        query = query.where(Job.investigation_id == investigation_id)
    job = session.execute(query.order_by(Job.created_at, Job.investigation_id).with_for_update(skip_locked=True).limit(1)).scalar_one_or_none()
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
    # Oldest available job first, whether new or recovering from a
    # crashed worker. A steady stream of new work cannot starve old leases.
    now = session.scalar(select(func.clock_timestamp()))
    job = session.execute(select(Job).where(
        Job.attempt < max_attempts,
        or_(Job.state == "queued",
            and_(Job.state == "running",
                 or_(Job.lease_expires_at.is_(None), Job.lease_expires_at <= now))),
    ).order_by(Job.created_at, Job.investigation_id)
      .with_for_update(skip_locked=True).limit(1)).scalar_one_or_none()
    if job is None:
        return None
    job.state, job.attempt = "running", job.attempt + 1
    acquired_at = session.scalar(select(func.clock_timestamp()))
    job.lease_token, job.lease_expires_at = secrets.token_hex(16), acquired_at + timedelta(seconds=lease_seconds)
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
    if job is None or job.state != "running" or job.lease_token != token or not job.lease_expires_at or job.lease_expires_at <= session.scalar(select(func.clock_timestamp())):
        return False
    investigation = session.get(Investigation, investigation_id)
    job.state, job.lease_token, job.lease_expires_at = "finished", None, None
    investigation.stage = None
    if error:
        investigation.status, investigation.error, investigation.report = "failed", error, None
    else:
        from .verification import validate_context_report
        if not validate_context_report(report):
            investigation.status, investigation.report = "failed", None
            investigation.error = {"code": "invalid_report", "message": "Processing did not produce a valid report."}
            job.last_error = "invalid_report"
        else:
            investigation.status, investigation.report, investigation.error = "completed", report, None
    session.commit()
    return True
