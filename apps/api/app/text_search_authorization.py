"""Trusted operator-only authorization for one exact claim sent to one provider."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
import re
import sys
from uuid import UUID

from sqlalchemy import select

from .db import session_factory
from .models import Investigation, Job, TextSearchAuthorization

PROVIDERS = frozenset({"tavily", "wikimedia"})


def claim_digest(claim):
    if not isinstance(claim,str) or not claim.strip() or len(claim)>2000:
        raise ValueError("invalid claim")
    return hashlib.sha256(claim.encode("utf-8")).hexdigest()


def authorize_text_search(factory, investigation_id, owner_scope, provider, expected_sha256):
    if (not isinstance(owner_scope,str) or not owner_scope.strip()
            or provider not in PROVIDERS or not isinstance(expected_sha256,str)
            or not re.fullmatch(r"[0-9a-f]{64}",expected_sha256)):
        raise ValueError("trusted owner, supported provider and exact reviewed claim digest required")
    with factory.begin() as session:
        job=session.execute(select(Job).where(Job.investigation_id==investigation_id)
                            .with_for_update()).scalar_one_or_none()
        investigation=session.get(Investigation,investigation_id)
        if (not job or not investigation or investigation.owner_scope!=owner_scope
                or job.state!="queued" or claim_digest(investigation.claim)!=expected_sha256):
            raise ValueError("investigation is not an eligible queued job for this owner and claim")
        existing=session.get(TextSearchAuthorization,investigation_id)
        if existing:
            if (existing.provider,existing.claim_sha256)!=(provider,expected_sha256):
                raise ValueError("different authorization already exists; revoke first")
            return "unchanged"
        session.add(TextSearchAuthorization(investigation_id=investigation_id,
                                           provider=provider,claim_sha256=expected_sha256))
        return "created"


def text_search_authorized_for_lease(factory, investigation_id, owner_scope, lease_token, provider, query):
    if provider not in PROVIDERS:
        return False
    try:
        digest=claim_digest(query)
    except (ValueError,UnicodeError):
        return False
    with factory() as session:
        row=session.execute(
            select(Job,Investigation.owner_scope,Investigation.claim,
                   TextSearchAuthorization.provider,TextSearchAuthorization.claim_sha256)
            .join(Investigation,Investigation.id==Job.investigation_id)
            .join(TextSearchAuthorization,TextSearchAuthorization.investigation_id==Job.investigation_id)
            .where(Job.investigation_id==investigation_id)).one_or_none()
        if not row:
            return False
        job, actual_owner, actual_claim, authorized_provider, authorized_digest=row
        return bool(actual_owner==owner_scope and job.state=="running"
                    and job.lease_token==lease_token and job.lease_expires_at
                    and job.lease_expires_at>datetime.now(timezone.utc)
                    and authorized_provider==provider
                    and authorized_digest==digest==claim_digest(actual_claim))


def revoke_text_search(factory, investigation_id, owner_scope):
    if not isinstance(owner_scope,str) or not owner_scope.strip():
        raise ValueError("trusted owner required")
    with factory.begin() as session:
        job=session.execute(select(Job).where(Job.investigation_id==investigation_id)
                            .with_for_update()).scalar_one_or_none()
        investigation=session.get(Investigation,investigation_id)
        if not job or not investigation or investigation.owner_scope!=owner_scope:
            raise ValueError("investigation is not accessible to this owner")
        existing=session.get(TextSearchAuthorization,investigation_id)
        if not existing:
            return "absent"
        session.delete(existing)
        return "revoked"


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--investigation-id",required=True,type=UUID)
    parser.add_argument("--owner-scope",required=True)
    parser.add_argument("--provider",choices=sorted(PROVIDERS))
    parser.add_argument("--expected-claim-sha256")
    parser.add_argument("--confirm-claim-disclosure",action="store_true")
    parser.add_argument("--revoke",action="store_true")
    args=parser.parse_args(argv)
    if args.revoke:
        if args.provider or args.expected_claim_sha256 or args.confirm_claim_disclosure:
            parser.error("--revoke cannot be combined with a new authorization")
    elif not (args.provider and args.expected_claim_sha256 and args.confirm_claim_disclosure):
        parser.error("provider, reviewed claim digest and explicit claim disclosure confirmation required")
    if not os.getenv("DATABASE_URL","").strip():
        print("DATABASE_URL is not configured",file=sys.stderr)
        return 2
    try:
        factory=session_factory(os.environ["DATABASE_URL"])
        action=(revoke_text_search(factory,args.investigation_id,args.owner_scope) if args.revoke
                else authorize_text_search(factory,args.investigation_id,args.owner_scope,
                                            args.provider,args.expected_claim_sha256))
        print("authorization "+action)
        return 0
    except ValueError as exc:
        print(str(exc),file=sys.stderr)
        return 1
    except Exception:
        print("authorization failed; check database configuration",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
