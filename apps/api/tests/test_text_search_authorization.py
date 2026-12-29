import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete

from app.db import session_factory
from app.models import Investigation, Job, TextSearchAuthorization
from app.run_worker import build_text_discovery
from app.text_search_authorization import (
    authorize_text_search, claim_digest, main, revoke_text_search, text_search_authorized_for_lease,
)

DATABASE_URL=os.getenv("POSTGRES_TEST_DATABASE_URL")


def test_cli_needs_exact_provider_digest_and_confirmation(monkeypatch):
    monkeypatch.setattr("app.text_search_authorization.session_factory",
                        lambda *_:pytest.fail("must not connect"))
    with pytest.raises(SystemExit):
        main(["--investigation-id",str(uuid.uuid4()),"--owner-scope","owner",
              "--provider","tavily","--expected-claim-sha256",claim_digest("claim")])
    with pytest.raises(SystemExit):
        main(["--investigation-id",str(uuid.uuid4()),"--owner-scope","owner",
              "--provider","tavily","--revoke"])


@pytest.fixture
def job():
    if not DATABASE_URL:
        pytest.skip("isolated PostgreSQL required")
    factory=session_factory(DATABASE_URL)
    owner=uuid.uuid4().hex
    claim="Review exact synthetic claim"
    with factory.begin() as session:
        investigation=Investigation(owner_scope=owner,claim=claim,timezone="UTC",status="queued")
        session.add(investigation);session.flush();iid=investigation.id
        session.add(Job(investigation_id=iid,state="queued",attempt=0))
    def lease():
        with factory.begin() as session:
            row=session.get(Job,iid)
            row.state="running";row.lease_token=owner
            row.lease_expires_at=datetime.now(timezone.utc)+timedelta(minutes=1)
    try:
        yield factory,owner,claim,iid,lease
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.id==iid))
        with factory() as session:
            assert session.get(TextSearchAuthorization,iid) is None
        factory.kw["bind"].dispose()


def test_authorization_binds_owner_provider_exact_claim_and_active_lease(job):
    factory,owner,claim,iid,lease=job
    digest=claim_digest(claim)
    assert not text_search_authorized_for_lease(factory,iid,owner,owner,"tavily",claim)
    for wrong_owner,provider,expected in [("other","tavily",digest),
                                            (owner,"unapproved-provider",digest),
                                            (owner,"tavily",claim_digest("wrong claim"))]:
        with pytest.raises(ValueError):
            authorize_text_search(factory,iid,wrong_owner,provider,expected)
    assert authorize_text_search(factory,iid,owner,"tavily",digest)=="created"
    assert authorize_text_search(factory,iid,owner,"tavily",digest)=="unchanged"
    assert not text_search_authorized_for_lease(factory,iid,owner,owner,"tavily",claim)
    lease()
    assert text_search_authorized_for_lease(factory,iid,owner,owner,"tavily",claim)
    for o,t,p,c in [("other",owner,"tavily",claim),(owner,"bad","tavily",claim),
                     (owner,owner,"unapproved-provider",claim),(owner,owner,"tavily",claim+" changed")]:
        assert not text_search_authorized_for_lease(factory,iid,o,t,p,c)
    with pytest.raises(ValueError):
        authorize_text_search(factory,iid,owner,"tavily",digest)
    with factory.begin() as session:
        session.get(Investigation,iid).claim=claim+" edited"
    assert not text_search_authorized_for_lease(factory,iid,owner,owner,"tavily",claim)
    with factory.begin() as session:
        session.get(Investigation,iid).claim=claim
        session.get(Job,iid).lease_expires_at=datetime.now(timezone.utc)-timedelta(seconds=1)
    assert not text_search_authorized_for_lease(factory,iid,owner,owner,"tavily",claim)
    with pytest.raises(ValueError):
        revoke_text_search(factory,iid,"someone-else")
    assert revoke_text_search(factory,iid,owner)=="revoked"
    assert revoke_text_search(factory,iid,owner)=="absent"


@pytest.mark.parametrize("authorized",[False,True])
def test_actual_worker_callback_does_not_disclose_without_consent_or_after_revocation(job,authorized):
    factory,owner,claim,iid,lease=job
    if authorized:
        authorize_text_search(factory,iid,owner,"tavily",claim_digest(claim))
    lease()
    calls=[]
    class Search:
        def search(self,query,*,limit):
            calls.append((query,limit))
            return []
    callback=build_text_discovery(factory,None,Search())
    result=callback(claim,owner,iid,owner)
    if authorized:
        assert result.source_ids==() and calls==[(claim,5)]
    else:
        assert result is None and not calls
    assert callback(claim+" changed",owner,iid,owner) is None
    assert callback(claim,"other-owner",iid,owner) is None
    assert callback(claim,owner,iid,"wrong-lease") is None
    before=list(calls)
    revoke_text_search(factory,iid,owner)
    assert callback(claim,owner,iid,owner) is None and calls==before


def test_revoke_between_initial_check_and_provider_call(job,monkeypatch):
    factory,owner,claim,iid,lease=job
    authorize_text_search(factory,iid,owner,"tavily",claim_digest(claim))
    lease()
    from app.discovery_service import discover_and_ingest
    def revoke_before_search(*args,**kwargs):
        revoke_text_search(factory,iid,owner)
        return discover_and_ingest(*args,**kwargs)
    monkeypatch.setattr("app.discovery_service.discover_and_ingest",revoke_before_search)
    class Search:
        def search(self,*args,**kwargs):
            pytest.fail("revoked claim must never leave process")
    callback=build_text_discovery(factory,None,Search())
    assert callback(claim,owner,iid,owner).source_ids==()


def test_revoked_during_provider_call_prevents_subsequent_fetch(job,monkeypatch):
    factory,owner,claim,iid,lease=job
    authorize_text_search(factory,iid,owner,"tavily",claim_digest(claim))
    lease()
    from app.web_discovery import DiscoveryLead
    monkeypatch.setattr("app.safe_fetch.fetch_source",lambda *_:pytest.fail("revoked discovery must not fetch"))
    class Search:
        def search(self,query,*,limit):
            revoke_text_search(factory,iid,owner)
            return [DiscoveryLead("https://example.test/article","test","synthetic")]
    result=build_text_discovery(factory,None,Search())(claim,owner,iid,owner)
    assert result.source_ids==() and result.rejected==1


def test_wikimedia_cannot_reuse_tavily_consent(job):
    factory,owner,claim,iid,lease=job
    authorize_text_search(factory,iid,owner,"tavily",claim_digest(claim))
    lease()
    class Search:
        def search(self,*args,**kwargs):
            pytest.fail("Wikimedia cannot reuse Tavily consent")
    assert build_text_discovery(factory,None,Search(),provider_name="wikimedia")(claim,owner,iid,owner) is None


def test_wikimedia_consent_and_real_private_ingestion(job,tmp_path,monkeypatch):
    from sqlalchemy import select
    from app.models import EvidenceSource
    from app.evidence_storage import EvidenceStore
    from app.web_discovery import DiscoveryLead
    from app.wikimedia_discovery import REVISION_PREFIX, PERMALINK_PREFIX, API, USER_AGENT, WikimediaSearch
    import io, json
    factory,owner,claim,iid,lease=job
    authorize_text_search(factory,iid,owner,"wikimedia",claim_digest(claim))
    lease()
    body=(b'<html about="//en.wikipedia.org/wiki/Special:Redirect/revision/12"><head>'
          b'<meta property="mw:pageNamespace" content="0"><meta property="mw:pageId" content="34">'
          b'<title>Article</title></head><body><p>Evidence from a synthetic article.</p></body></html>')
    class Response(io.BytesIO):
        def __init__(self,raw,url,headers):
            super().__init__(raw);self.url=url;self.headers=headers;self.status=200
        def geturl(self):return self.url
    def opener(request,timeout):
        assert request.get_header("User-agent")==USER_AGENT
        if request.full_url.startswith(API+"?"):
            data={"query":{"pages":[{"pageid":34,"index":1,"title":"Article","ns":0,
                                      "revisions":[{"revid":12}]}]}}
            return Response(json.dumps(data).encode(),request.full_url,{"Content-Type":"application/json"})
        assert request.full_url==REVISION_PREFIX+"12/html"
        return Response(body,request.full_url,{"Content-Type":"text/html","Content-Revision-Id":"12"})
    search=WikimediaSearch(opener=opener)
    store=EvidenceStore(str(tmp_path/"evidence"))
    try:
        result=build_text_discovery(factory,store,search,provider_name="wikimedia")(claim,owner,iid,owner)
        assert len(result.source_ids)==1
        with factory() as session:
            source=session.get(EvidenceSource,result.source_ids[0])
            assert source.visibility=="private" and source.owner_scope==owner
            assert source.source_url==PERMALINK_PREFIX+"12" and source.license_metadata["license"]=="CC-BY-SA-4.0"
            assert source.provenance["wikimedia_revision_id"]==12
            assert (tmp_path/"evidence"/source.provenance["article_storage_key"]).read_bytes()==body
    finally:
        with factory.begin() as session:
            session.execute(delete(EvidenceSource).where(EvidenceSource.owner_scope==owner))
