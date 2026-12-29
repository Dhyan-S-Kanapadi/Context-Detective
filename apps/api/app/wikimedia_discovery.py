"""No-key English Wikipedia search and verified revision provenance.

The provider returns only indexed encyclopedia leads, never a factual verdict.
All article HTML goes through the bounded safe-fetch and extraction boundary.
"""
import json
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError
from html.parser import HTMLParser
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from .web_discovery import DiscoveryLead, DiscoveryUnavailable, MAX_RESPONSE_BYTES, _NoRedirect
from .safe_fetch import MAX_SOURCE_BYTES, FetchRejected, FetchedSource

PROVIDER = "wikimedia"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "ContextDetective/1.0 (https://github.com/Dhyan-S-Kanapadi/Context-Detective)"
REVISION_PREFIX = "https://en.wikipedia.org/w/rest.php/v1/revision/"
PERMALINK_PREFIX = "https://en.wikipedia.org/w/index.php?oldid="
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
TERMS_URL = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use"
_PATTERN = re.compile(re.escape(REVISION_PREFIX) + r"([1-9][0-9]{0,18})/html")


def positive_id(value):
    return type(value) is int and 1 <= value < 10**19


def revision_id(url):
    match = _PATTERN.fullmatch(url) if isinstance(url,str) else None
    if not match:
        raise FetchRejected("invalid Wikimedia revision URL")
    return int(match.group(1))


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("duplicate provider response member")
        result[key]=value
    return result


class WikimediaSearch:
    def __init__(self, *, timeout=10.0, opener=None):
        if not isinstance(timeout,(int,float)) or not 0 < timeout <= 30:
            raise ValueError("invalid Wikimedia timeout")
        self._timeout=timeout
        self._opener=opener or build_opener(_NoRedirect()).open
        self._last_request=None
        self._not_before=0.0

    def _admit(self):
        now=time.monotonic()
        if now < self._not_before:
            raise DiscoveryUnavailable("Wikimedia deferred due to provider throttling")
        if self._last_request is not None:
            delay=1.0-(now-self._last_request)
            if delay>0:
                time.sleep(delay)
        self._last_request=time.monotonic()

    def _defer(self, response=None):
        # Honor Retry-After as either seconds or a standard HTTP date. If the
        # value is absent or malformed, use a conservative one-minute pause.
        delay=60.0
        value=(getattr(response,"headers",{}) or {}).get("Retry-After") if response is not None else None
        if isinstance(value,str):
            try:
                if re.fullmatch(r"[0-9]{1,10}",value):
                    delay=max(1.0,float(value))
                else:
                    when=parsedate_to_datetime(value)
                    delay=max(1.0,(when-datetime.now(timezone.utc)).total_seconds())
            except (ValueError,TypeError,OverflowError):
                pass
        self._not_before=max(self._not_before,time.monotonic()+delay)

    def fetch_revision(self,url,*,permit=None):
        # This is deliberately NOT a generic URL fetcher. The full URI is
        # reconstructed from a validated integer ID and fixed Wikimedia host.
        # It can use a trusted system HTTPS proxy; TLS and redirect rejection
        # still apply. Generic web leads stay behind the DNS-pinned fetcher.
        rev=revision_id(url)
        expected=REVISION_PREFIX+str(rev)+"/html"
        request=Request(expected,headers={"User-Agent":USER_AGENT,
                        "Accept":"text/html","Accept-Encoding":"identity"},method="GET")
        try:
            self._admit()
            if permit is not None and not permit():
                raise FetchRejected("Wikimedia authorization no longer valid")
            deadline=time.monotonic()+self._timeout
            with self._opener(request,timeout=self._timeout) as response:
                if (response.status!=200 or response.geturl()!=expected
                        or response.headers.get("Content-Type","").split(";",1)[0].lower().strip()!="text/html"
                        or response.headers.get("Content-Encoding","identity").lower() not in ("","identity")
                        or response.headers.get("Content-Revision-Id")!=str(rev)):
                    raise FetchRejected("unexpected Wikimedia revision response")
                chunks=[];size=0
                while True:
                    if time.monotonic()>=deadline:
                        raise FetchRejected("Wikimedia fetch budget exceeded")
                    chunk=response.read(min(65536,MAX_SOURCE_BYTES+1-size))
                    if not chunk:
                        break
                    size+=len(chunk)
                    if size>MAX_SOURCE_BYTES:
                        raise FetchRejected("Wikimedia revision exceeds byte limit")
                    chunks.append(chunk)
            return FetchedSource(expected,"text/html",b"".join(chunks))
        except HTTPError as exc:
            if exc.code in (429,503):
                self._defer(exc)
            raise FetchRejected("Wikimedia revision unavailable") from None
        except (DiscoveryUnavailable,FetchRejected):
            raise FetchRejected("Wikimedia revision unavailable or rejected") from None
        except Exception:
            raise FetchRejected("Wikimedia revision unavailable") from None


    def search(self,query,*,limit=5,permit=None):
        if (not isinstance(query,str) or not query.strip() or len(query)>2000
                or type(limit) is not int or not 1 <= limit <= 5):
            raise ValueError("query and limit exceed Wikimedia bounds")
        params={"action":"query","generator":"search","gsrsearch":query,
                "gsrnamespace":"0","gsrlimit":limit,"prop":"revisions",
                "rvprop":"ids","format":"json","formatversion":"2","maxlag":"5"}
        request=Request(API+"?"+urlencode(params),
                        headers={"User-Agent":USER_AGENT,"Accept":"application/json",
                                 "Accept-Encoding":"identity"},method="GET")
        try:
            self._admit()
            if permit is not None and not permit():
                raise DiscoveryUnavailable("Wikimedia authorization no longer valid")
            with self._opener(request,timeout=self._timeout) as response:
                body=response.read(MAX_RESPONSE_BYTES+1)
            if len(body)>MAX_RESPONSE_BYTES:
                raise ValueError("response too large")
            value=json.loads(body,object_pairs_hook=_unique)
            if not isinstance(value,dict) or "error" in value:
                if isinstance(value,dict) and isinstance(value.get("error"),dict) and value["error"].get("code") in ("maxlag","ratelimited"):
                    self._defer()
                raise ValueError("provider failure")
            if "query" not in value:
                # MediaWiki successful zero-result responses may omit query.
                if value.get("batchcomplete") is True:
                    return []
                raise ValueError("unexpected response")
            pages=value["query"]["pages"]
            if not isinstance(pages,list) or len(pages)>limit:
                raise ValueError("unexpected result count")
        except HTTPError as exc:
            if exc.code in (429,503):
                self._defer(exc)
            raise DiscoveryUnavailable("text discovery provider unavailable") from None
        except Exception:
            raise DiscoveryUnavailable("text discovery provider unavailable") from None
        candidates=[]
        for row in pages:
            if not isinstance(row,dict):
                continue
            title,page,index=row.get("title"),row.get("pageid"),row.get("index")
            revisions=row.get("revisions")
            if (row.get("ns")!=0 or not positive_id(page) or not positive_id(index)
                    or index>limit or not isinstance(title,str) or not title.strip()
                    or len(title)>250 or any(ord(c)<32 or ord(c)==127 for c in title)
                    or not isinstance(revisions,list) or len(revisions)!=1
                    or not isinstance(revisions[0],dict) or "texthidden" in revisions[0]):
                continue
            rev=revisions[0].get("revid")
            if not positive_id(rev):
                continue
            candidates.append((index,page,rev,title))
        leads=[];seen_pages=set();seen_revs=set()
        for _,page,rev,title in sorted(candidates):
            if page in seen_pages or rev in seen_revs:
                continue
            seen_pages.add(page);seen_revs.add(rev)
            # Never follow provider-supplied URLs or reuse search snippets.
            leads.append(DiscoveryLead(REVISION_PREFIX+str(rev)+"/html",title,"",PROVIDER))
        return leads


class _RevisionHead(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.about=[];self.namespace=[];self.page=[];self.titles=[]
        self.in_title=False;self.in_head=False;self.done=False

    def handle_starttag(self,tag,attrs):
        if self.done:
            return
        attr=dict(attrs)
        if tag=="html":
            self.about.append(attr.get("about"))
        elif tag=="head":
            self.in_head=True
        elif tag=="body":
            self.done=True
        elif self.in_head and tag=="meta":
            if attr.get("property")=="mw:pageNamespace":
                self.namespace.append(attr.get("content"))
            if attr.get("property")=="mw:pageId":
                self.page.append(attr.get("content"))
        elif self.in_head and tag=="title":
            self.in_title=True
            self.titles.append("")

    def handle_data(self,data):
        if self.in_title and not self.done:
            self.titles[-1]+=data

    def handle_endtag(self,tag):
        if tag=="title":
            self.in_title=False
        elif tag=="head":
            self.in_head=False;self.done=True


def revision_provenance(fetched,expected_title):
    """Require the exact revision ID and article namespace in actual HTML."""
    rev=revision_id(fetched.url)
    if fetched.content_type!="text/html" or not 1 <= len(fetched.body)<=MAX_SOURCE_BYTES:
        raise FetchRejected("invalid Wikimedia revision response")
    parser=_RevisionHead()
    try:
        parser.feed(fetched.body.decode("utf-8"))
        parser.close()
    except (UnicodeError,ValueError):
        raise FetchRejected("invalid Wikimedia revision HTML") from None
    expected_about="//en.wikipedia.org/wiki/Special:Redirect/revision/"+str(rev)
    if (parser.about not in ([expected_about],["https:"+expected_about])
            or parser.namespace!=["0"] or len(parser.page)!=1
            or not isinstance(parser.page[0],str) or not re.fullmatch(r"[1-9][0-9]{0,18}",parser.page[0])
            or parser.titles!=[expected_title]):
        raise FetchRejected("Wikimedia revision metadata does not match the source")
    permalink=PERMALINK_PREFIX+str(rev)
    return permalink, {
        "license": "CC-BY-SA-4.0",
        "license_url": LICENSE_URL,
        "attribution": "Wikipedia contributors",
        "attribution_url": permalink,
        "terms_url": TERMS_URL,
        "modifications": "HTML text extraction and passage segmentation",
        "scope": "Wikipedia article text; third-party exceptions may apply",
    }, {"wikimedia_revision_id": rev,"wikimedia_page_id":int(parser.page[0]),
        "original_article_url":permalink,"fetch_url":fetched.url}
