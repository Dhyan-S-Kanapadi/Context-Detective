import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from app.safe_fetch import FetchedSource, FetchRejected
from app.web_discovery import DiscoveryUnavailable
from app.wikimedia_discovery import (
    API, LICENSE_URL, PERMALINK_PREFIX, REVISION_PREFIX, USER_AGENT,
    WikimediaSearch, revision_provenance,
)


def page(pageid,rev,index,title="Article",**extra):
    return {"pageid":pageid,"index":index,"title":title,"ns":0,
            "revisions":[{"revid":rev}],"fullurl":"https://attacker.example/",**extra}


def search_provider(pages,requests=None):
    def opener(request,timeout):
        if requests is not None:
            requests.append((request,timeout))
        return io.BytesIO(json.dumps({"query":{"pages":pages}}).encode())
    return WikimediaSearch(opener=opener)


def test_search_fixed_endpoint_rank_and_no_untrusted_url_or_snippet():
    calls=[]
    actual=search_provider([page(2,23,2,"Second"),page(1,12,1,"First")],calls).search(
        "public claim & action=edit",limit=2)
    assert [lead.url for lead in actual]==[REVISION_PREFIX+"12/html",REVISION_PREFIX+"23/html"]
    assert all(lead.snippet=="" and lead.provider=="wikimedia" for lead in actual)
    request,timeout=calls[0]
    parsed=urlsplit(request.full_url)
    assert parsed.scheme+"://"+parsed.netloc+parsed.path==API
    assert request.method=="GET" and timeout==10
    assert request.get_header("User-agent")==USER_AGENT
    query=parse_qs(parsed.query)
    assert query["action"]==["query"] and query["gsrsearch"]==["public claim & action=edit"]
    assert query["gsrnamespace"]==["0"] and query["gsrlimit"]==["2"]


def test_bad_and_duplicate_results_are_not_fetched():
    result=search_provider([page(1,10,1,"Good"),page(1,11,2,"Duplicate page"),
                            page(3,True,3,"Boolean id"),page(4,12,4,"Other namespace",ns=1),
                            page(5,13,5,"Good second")]).search("query",limit=5)
    assert [lead.url for lead in result]==[REVISION_PREFIX+"10/html",REVISION_PREFIX+"13/html"]


@pytest.mark.parametrize("raw", [b'{"error":{"code":"maxlag"}}',b'{"query":{}}',
                                 b'{"query":{"pages":[{"pageid":1}]},"query":{}}',
                                 b"x"*1000001])
def test_invalid_or_throttled_provider_response_is_unavailable(raw):
    p=WikimediaSearch(opener=lambda *_ ,**__:io.BytesIO(raw))
    with pytest.raises(DiscoveryUnavailable):
        p.search("query")


def test_valid_empty_result():
    p=WikimediaSearch(opener=lambda *_,**__:io.BytesIO(b'{"batchcomplete":true}'))
    assert p.search("absent")==[]


def html(rev=12,pageid=1,ns=0,title="Article"):
    return (f'<html about="//en.wikipedia.org/wiki/Special:Redirect/revision/{rev}">'
            f'<head><meta property="mw:pageNamespace" content="{ns}">'
            f'<meta property="mw:pageId" content="{pageid}"><title>{title}</title></head>'
            '<body><p>Synthetic article body for retrieval tests.</p></body></html>').encode()


def test_revision_provenance_binds_original_bytes_to_human_permalink_and_attribution():
    fetched=FetchedSource(REVISION_PREFIX+"12/html","text/html",html())
    url,lic,prov=revision_provenance(fetched,"Article")
    assert url==PERMALINK_PREFIX+"12"
    assert lic["license_url"]==LICENSE_URL and lic["attribution"]=="Wikipedia contributors"
    assert prov["wikimedia_revision_id"]==12 and prov["wikimedia_page_id"]==1
    assert prov["fetch_url"]==fetched.url and lic["attribution_url"]==url


@pytest.mark.parametrize("body,url", [
    (html(rev=13),REVISION_PREFIX+"12/html"),(html(ns=1),REVISION_PREFIX+"12/html"),
    (html(pageid="bad"),REVISION_PREFIX+"12/html"),(html(title="Other"),REVISION_PREFIX+"12/html"),
    (html(), "https://attacker.example/revision/12/html"),
    (html().replace(b'</head>',b'<meta property="mw:pageId" content="2"></head>'),REVISION_PREFIX+"12/html"),
])
def test_revision_metadata_conflicts_reject(body,url):
    with pytest.raises(FetchRejected):
        revision_provenance(FetchedSource(url,"text/html",body),"Article")


class RevisionResponse(io.BytesIO):
    def __init__(self,raw,url,headers=None):
        super().__init__(raw)
        self.url=url
        self.status=200
        self.headers=headers or {"Content-Type":"text/html","Content-Revision-Id":"12"}
    def geturl(self):
        return self.url


def test_fixed_revision_transport_only_exact_host_and_id():
    calls=[]
    def opener(request,timeout):
        calls.append(request.full_url)
        return RevisionResponse(html(),request.full_url)
    provider=WikimediaSearch(opener=opener)
    for url in ["https://attacker.example/w/rest.php/v1/revision/12/html",
                REVISION_PREFIX+"12/html?x=arbitrary",REVISION_PREFIX+"../html"]:
        with pytest.raises(FetchRejected):
            provider.fetch_revision(url)
    assert not calls
    fetched=provider.fetch_revision(REVISION_PREFIX+"12/html")
    assert fetched.body==html() and calls==[REVISION_PREFIX+"12/html"]


@pytest.mark.parametrize("headers,url",[
    ({"Content-Type":"text/html","Content-Revision-Id":"99"},REVISION_PREFIX+"12/html"),
    ({"Content-Type":"text/html","Content-Revision-Id":"12","Content-Encoding":"gzip"},REVISION_PREFIX+"12/html"),
    ({"Content-Type":"text/html","Content-Revision-Id":"12"},"https://attacker.example/redirect")
])
def test_revision_response_header_or_url_mismatch_denied(headers,url):
    p=WikimediaSearch(opener=lambda *_ ,**__:RevisionResponse(html(),url,headers))
    with pytest.raises(FetchRejected):
        p.fetch_revision(REVISION_PREFIX+"12/html")


def test_throttle_stops_following_search_and_fetch_without_new_requests():
    from urllib.error import HTTPError
    calls=[]
    def opener(request,timeout):
        calls.append(request.full_url)
        raise HTTPError(request.full_url,429,"rate limited",{"Retry-After":"120"},None)
    p=WikimediaSearch(opener=opener)
    with pytest.raises(DiscoveryUnavailable):
        p.search("claim")
    with pytest.raises(DiscoveryUnavailable):
        p.search("another")
    with pytest.raises(FetchRejected):
        p.fetch_revision(REVISION_PREFIX+"12/html")
    assert len(calls)==1


def test_revocation_after_pacing_prevents_request():
    p=WikimediaSearch(opener=lambda *_,**__:pytest.fail("must not disclose"))
    with pytest.raises(DiscoveryUnavailable):
        p.search("private synthetic claim",permit=lambda:False)
    with pytest.raises(FetchRejected):
        p.fetch_revision(REVISION_PREFIX+"12/html",permit=lambda:False)
