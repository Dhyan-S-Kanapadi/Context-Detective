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
    if web and not stored:
        raise ValueError("web discovery requires stored retrieval to be enabled")
    if image_query and not stored:
        raise ValueError("image query requires stored retrieval to be enabled")
    required = ["DATABASE_URL"]
    if stored:
        required.append("CONTEXT_DETECTIVE_UPLOAD_DIRECTORY")
    if web:
        required.extend(["TAVILY_API_KEY", "CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY"])
    missing = [name for name in required if not env.get(name, "").strip()]
    if missing:
        raise ValueError("missing worker configuration: " + ", ".join(missing))


def main():
    validate_worker_configuration(os.environ)
    factory = session_factory(os.environ["DATABASE_URL"])
    runner = DefaultRunner()
    if os.getenv("CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED", "false").lower() == "true":
        from .embeddings import ClipProvider
        discovery = None
        store = None
        if os.getenv("CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED", "false").lower() == "true":
            from .discovery_service import discover_and_ingest
            from .evidence_storage import EvidenceStore
            from .web_discovery import TavilySearch
            search = TavilySearch(os.environ["TAVILY_API_KEY"])
            store = EvidenceStore(os.environ["CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY"])
            def discovery(query, owner, investigation_id, token):
                return discover_and_ingest(query, owner_scope=owner, search_provider=search, factory=factory, store=store, lease=(investigation_id, token))
        runner = DefaultRunner(factory, ClipProvider(cache_folder=os.getenv("HF_HOME")), os.environ["CONTEXT_DETECTIVE_UPLOAD_DIRECTORY"], discovery, store, use_image_query=os.getenv("CONTEXT_DETECTIVE_IMAGE_QUERY_ENABLED", "false").lower() == "true")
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
            logging.exception("Stored retrieval processing failed")
            report, error = None, {"code": "pipeline_not_implemented", "message": "Processing is not available yet."}
        finally:
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=5)
        with factory() as session:
            finish_job(session, investigation_id, token, report, error)

if __name__ == "__main__":
    main()
