import os
import logging
import math
import signal
import time
import threading
from contextlib import contextmanager
from sqlalchemy.exc import SQLAlchemyError
from .db import runtime_session_factory as session_factory
from .worker import DefaultRunner, claim_job, finish_job, renew_job_lease
from .worker_health import WorkerStatus, configured_path
from .model_privacy import TELEMETRY_OPTOUTS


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
        if any(env.get(key) != "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", *TELEMETRY_OPTOUTS)):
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


def worker_poll_seconds(env):
    """Reject invalid intervals at startup, including NaN and infinity."""
    try:
        interval = float(env.get("CONTEXT_DETECTIVE_WORKER_POLL_SECONDS", "2"))
    except (TypeError, ValueError):
        raise ValueError("worker poll interval must be between 0.05 and 60 seconds") from None
    if not math.isfinite(interval) or not 0.05 <= interval <= 60:
        raise ValueError("worker poll interval must be between 0.05 and 60 seconds")
    return interval


JOB_TIMEOUT_EXIT = 75


def worker_attempt_seconds(env):
    """Limit each claimed attempt; do not confuse a live lease with progress."""
    try:
        seconds = int(env.get("CONTEXT_DETECTIVE_WORKER_ATTEMPT_SECONDS", "600"))
    except (TypeError, ValueError):
        raise ValueError("worker attempt timeout must be 60–3600 whole seconds") from None
    if not 60 <= seconds <= 3600:
        raise ValueError("worker attempt timeout must be 60–3600 whole seconds")
    return seconds


@contextmanager
def attempt_watchdog(seconds):
    """Terminate this dedicated worker on deadline, without mutating the job.

    Never attempt to kill a Python inference thread or release an active
    lease while it may still be making writes. Terminate the process instead.
    The existing database expiry/token rules handle uncertain commit outcomes.
    """
    if seconds is None:
        yield
        return
    # A distinct exit status is machine-readable. Do not log or publish a
    # status file here: a blocked logger, filesystem or DB must not delay exit.
    timer = threading.Timer(seconds, os._exit, args=(JOB_TIMEOUT_EXIT,))
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        # Never let this attempt's timer survive into another claim.
        timer.join()


def run_worker_loop(factory, runner, should_stop, *, poll_seconds=2, heartbeat_seconds=15,
                    status=None, max_attempt_seconds=None):
    """Drain a claimed job on shutdown; never deliberately abandon its lease.

    The signal handler only sets a flag. Signals arriving during a claim
    transaction may leave one already-claimed job to drain. Forced process
    death leaves the lease to expire; a replacement worker can reclaim it.
    """
    def observed(state):
        if status is not None:
            status.record("draining" if should_stop() else state)

    while not should_stop():
        with factory() as session:
            claimed = claim_job(session)
        if not claimed:
            observed("idle")
            deadline = time.monotonic() + poll_seconds
            while not should_stop():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, .25))
            continue
        investigation_id, token, _ = claimed
        # The max attempt budget covers the runner, terminal commit and
        # heartbeat shutdown. It remains active during graceful drain.
        with attempt_watchdog(max_attempt_seconds):
            observed("working")
            stop_heartbeat = threading.Event()

            def heartbeat():
                while not stop_heartbeat.wait(heartbeat_seconds):
                    try:
                        with factory() as session:
                            if not renew_job_lease(session, investigation_id, token):
                                logging.warning("Job lease was lost")
                                observed("degraded")
                                return
                        observed("working")
                    except Exception:
                        # A transient error does not prove loss of authority.
                        # Retry on the next tick; the DB prevents reviving
                        # expired leases or extending a replacement's token.
                        logging.warning("Job lease renewal failed; will retry")
                        observed("degraded")

            heartbeat_thread = threading.Thread(target=heartbeat, name="job-lease-heartbeat", daemon=True)
            heartbeat_thread.start()
            try:
                try:
                    report, error = runner.run(investigation_id, token)
                except Exception:
                    # Provider/DB exceptions may include private claim data.
                    logging.error("Investigation processing failed")
                    report, error = None, {"code": "processing_failed", "message": "Investigation processing failed."}
                # Keep the heartbeat active until completion commits, including
                # during drain. The database fences stale attempts.
                with factory() as session:
                    finalized = finish_job(session, investigation_id, token, report, error)
                    if not finalized:
                        logging.warning("Job completion rejected: lease no longer valid")
            finally:
                stop_heartbeat.set()
                heartbeat_thread.join(timeout=5)
            if heartbeat_thread.is_alive():
                # Never reuse the loop's captured job identity while an old
                # heartbeat is still blocked in the database.
                observed("degraded")
                raise RuntimeError("job heartbeat did not stop; worker must restart")
        observed("idle" if finalized else "degraded")
    observed("draining")


def main():
    validate_worker_configuration(os.environ)
    poll_seconds = worker_poll_seconds(os.environ)
    max_attempt_seconds = worker_attempt_seconds(os.environ)
    shutdown_requested = False

    def request_shutdown(_signum, _frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    # Install before expensive model initialization as well as job polling.
    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    status = None
    try:
        path = configured_path(os.environ)
        if path is not None:
            status = WorkerStatus(path)
            status.publish("starting")
    except (OSError, ValueError, AttributeError, IndexError):
        logging.error("Worker status initialization failed")
        raise SystemExit(1) from None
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
    if offline and not shutdown_requested:
        print("Offline evidence worker ready (pinned CLIP/NLI and local OCR; discovery disabled).", flush=True)
    try:
        run_worker_loop(factory, runner, lambda: shutdown_requested, poll_seconds=poll_seconds,
                        status=status, max_attempt_seconds=max_attempt_seconds)
    except SQLAlchemyError:
        # A failed claim/finish may have committed. Leave the lease fencing
        # unchanged; fail for the supervisor instead of exposing DB details
        # or blindly replaying a transaction with an uncertain outcome.
        logging.error("Worker database operation failed; restart required")
        if status is not None:
            status.record("failed")
        raise SystemExit(1) from None
    finally:
        factory.kw["bind"].dispose()
    if status is not None:
        status.record("stopped")
    logging.warning("Worker stopped accepting jobs and finished its drain")


if __name__ == "__main__":
    main()
