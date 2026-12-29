import os
import logging
import time
import threading
from .db import session_factory
from .worker import DefaultRunner, claim_job, finish_job, renew_job_lease


def validate_worker_configuration(env):
    """Validate opt-in settings before loading models or processing jobs."""
    stored = env.get("CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED", "false").lower() == "true"
    web = env.get("CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED", "false").lower() == "true"
    image_query = env.get("CONTEXT_DETECTIVE_IMAGE_QUERY_ENABLED", "false").lower() == "true"
    image_discovery = env.get("CONTEXT_DETECTIVE_IMAGE_DISCOVERY_ENABLED", "false").lower() == "true"
    context_report = env.get("CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED", "false").lower() == "true"
    local_nli = env.get("CONTEXT_DETECTIVE_LOCAL_NLI_ENABLED", "false").lower() == "true"
    local_ocr = env.get("CONTEXT_DETECTIVE_LOCAL_OCR_ENABLED", "false").lower() == "true"
    offline = env.get("CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED", "false").lower() == "true"
    if offline:
        if web or image_discovery:
            raise ValueError("offline evidence worker prohibits external discovery")
        if not all((stored, image_query, context_report, local_nli, local_ocr)):
            raise ValueError("offline evidence worker requires local retrieval, image query, context, NLI and OCR")
        if env.get("HF_HUB_OFFLINE") != "1" or env.get("TRANSFORMERS_OFFLINE") != "1":
            raise ValueError("offline evidence worker requires offline model settings")
    if local_ocr and not stored:
        raise ValueError("local OCR requires stored retrieval")
    if local_nli and not context_report:
        raise ValueError("local NLI requires context reports to be enabled")
    if context_report and not stored:
        raise ValueError("context report requires stored retrieval to be enabled")
    if web and not stored:
        raise ValueError("web discovery requires stored retrieval to be enabled")
    if image_query and not stored:
        raise ValueError("image query requires stored retrieval to be enabled")
    if image_discovery and not stored:
        raise ValueError("image discovery requires stored retrieval to be enabled")
    text_provider = env.get("CONTEXT_DETECTIVE_TEXT_SEARCH_PROVIDER", "tavily")
    if text_provider not in {"tavily", "wikimedia"}:
        raise ValueError("unsupported text-search provider")
    required = ["DATABASE_URL"]
    if offline:
        required.extend(("CONTEXT_DETECTIVE_VERIFIED_CLIP_CACHE", "CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY"))
    if stored:
        required.append("CONTEXT_DETECTIVE_UPLOAD_DIRECTORY")
    if local_nli:
        required.append("CONTEXT_DETECTIVE_NLI_MODEL_DIRECTORY")
    if web and text_provider == "tavily":
        required.append("TAVILY_API_KEY")
    if image_discovery:
        required.append("SERPAPI_API_KEY")
    if web or image_discovery:
        required.append("CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY")
    missing = [name for name in required if not env.get(name, "").strip()]
    if missing:
        raise ValueError("missing worker configuration: " + ", ".join(missing))


def build_text_discovery(factory, store, provider, *, provider_name="tavily", limit=5):
    """Global worker opt-in is not consent to disclose an individual claim."""
    from .discovery_service import discover_and_ingest
    from .text_search_authorization import text_search_authorized_for_lease
    from .safe_fetch import FetchRejected, fetch_source

    def discover(query, owner, investigation_id, token):
        def authorized():
            return text_search_authorized_for_lease(
                factory, investigation_id, owner, token, provider_name, query)
        if not authorized():
            return None

        class AuthorizedSearch:
            def search(self, outbound_query, *, limit):
                # Recheck immediately before invoking the real provider.
                if outbound_query != query or not authorized():
                    return []
                if provider_name == "wikimedia":
                    leads = provider.search(outbound_query, limit=limit, permit=authorized)
                else:
                    leads = provider.search(outbound_query, limit=limit)
                # Consent is provider-specific; never ingest a cross-provider lead.
                return [lead for lead in leads if lead.provider == provider_name]

        def authorized_fetch(url):
            if not authorized():
                raise FetchRejected("text discovery authorization no longer valid")
            if provider_name == "wikimedia":
                from .wikimedia_discovery import revision_id
                revision_id(url)
                return provider.fetch_revision(url,permit=authorized)
            return fetch_source(url)

        return discover_and_ingest(
            query, owner_scope=owner, search_provider=AuthorizedSearch(),
            factory=factory, store=store, lease=(investigation_id, token),
            fetch=authorized_fetch, limit=limit)
    return discover


def build_public_image_discovery(factory, store, provider):
    """Build an opt-in callback; no authorization means no provider request."""
    from .discovery_service import discover_public_image_and_ingest
    from .image_search_authorization import authorized_public_image_for_lease
    def discover(owner, investigation_id, token):
        image_url = authorized_public_image_for_lease(factory, investigation_id, owner, token)
        if image_url is None:
            return None
        return discover_public_image_and_ingest(image_url, owner_scope=owner, image_provider=provider,
                                                factory=factory, store=store, lease=(investigation_id, token))
    return discover


def main():
    validate_worker_configuration(os.environ)
    offline = os.getenv("CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED", "false").lower() == "true"
    factory = session_factory(os.environ["DATABASE_URL"])
    runner = DefaultRunner()
    if os.getenv("CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED", "false").lower() == "true":
        from .embeddings import ClipProvider
        discovery = None
        image_discovery = None
        store = None
        web_enabled = os.getenv("CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED", "false").lower() == "true"
        image_enabled = os.getenv("CONTEXT_DETECTIVE_IMAGE_DISCOVERY_ENABLED", "false").lower() == "true"
        evidence_dir = os.getenv("CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY", "").strip()
        if evidence_dir:
            from .evidence_storage import EvidenceStore
            store = EvidenceStore(evidence_dir, create=offline or web_enabled or image_enabled)
        if web_enabled:
            text_provider = os.getenv("CONTEXT_DETECTIVE_TEXT_SEARCH_PROVIDER", "tavily")
            if text_provider == "wikimedia":
                from .wikimedia_discovery import WikimediaSearch
                search = WikimediaSearch()
            else:
                from .web_discovery import TavilySearch
                search = TavilySearch(os.environ["TAVILY_API_KEY"])
            discovery = build_text_discovery(factory, store, search, provider_name=text_provider)
        if image_enabled:
            from .image_discovery import SerpApiLens
            image_discovery = build_public_image_discovery(factory, store, SerpApiLens(os.environ["SERPAPI_API_KEY"]))
        verification_provider = None
        if os.getenv("CONTEXT_DETECTIVE_LOCAL_NLI_ENABLED", "false").lower() == "true":
            from .local_nli import LocalNliProvider
            verification_provider = LocalNliProvider(os.environ["CONTEXT_DETECTIVE_NLI_MODEL_DIRECTORY"])
        ocr_provider = None
        if os.getenv("CONTEXT_DETECTIVE_LOCAL_OCR_ENABLED", "false").lower() == "true":
            from .local_ocr import LocalTesseract
            ocr_provider = LocalTesseract(
                executable=os.getenv("CONTEXT_DETECTIVE_TESSERACT_EXECUTABLE") or None,
                tessdata_directory=os.getenv("CONTEXT_DETECTIVE_TESSDATA_DIRECTORY") or None)
        runner = DefaultRunner(factory, ClipProvider(cache_folder=os.getenv("HF_HOME"), verified_local_cache=os.environ["CONTEXT_DETECTIVE_VERIFIED_CLIP_CACHE"] if offline else None), os.environ["CONTEXT_DETECTIVE_UPLOAD_DIRECTORY"], discovery, store, use_image_query=os.getenv("CONTEXT_DETECTIVE_IMAGE_QUERY_ENABLED", "false").lower() == "true", image_discovery=image_discovery, context_report=os.getenv("CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED", "false").lower() == "true", verification_provider=verification_provider, ocr_provider=ocr_provider)
    if offline:
        print("Offline evidence worker ready (pinned CLIP/NLI and local OCR; discovery disabled).", flush=True)
    while True:
        with factory() as session:
            claimed = claim_job(session)
        if not claimed:
            time.sleep(float(os.getenv("CONTEXT_DETECTIVE_WORKER_POLL_SECONDS", "2")))
            continue
        investigation_id, token, _ = claimed
        stop_heartbeat = threading.Event()
        def heartbeat(job_id=investigation_id, lease_token=token, stop_event=stop_heartbeat):
            while not stop_event.wait(15):
                try:
                    with factory() as session:
                        if not renew_job_lease(session, job_id, lease_token):
                            logging.warning("Job lease was lost")
                            return
                except Exception:
                    logging.exception("Job lease renewal failed")
                    return
        heartbeat_thread = threading.Thread(target=heartbeat, name="job-lease-heartbeat", daemon=True)
        heartbeat_thread.start()
        try:
            report, error = runner.run(investigation_id, token)
        except Exception:
            logging.exception("Investigation processing failed")
            report, error = None, {"code": "processing_failed", "message": "Investigation processing failed."}
        finally:
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=5)
        with factory() as session:
            finish_job(session, investigation_id, token, report, error)

if __name__ == "__main__":
    main()
