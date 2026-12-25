import os
import logging
import time
from .db import session_factory
from .worker import DefaultRunner, claim_job, finish_job


def validate_worker_configuration(env):
    """Validate opt-in settings before loading models or processing jobs."""
    stored = env.get("CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED", "false").lower() == "true"
    web = env.get("CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED", "false").lower() == "true"
    if web and not stored:
        raise ValueError("web discovery requires stored retrieval to be enabled")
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
        runner = DefaultRunner(factory, ClipProvider(cache_folder=os.getenv("HF_HOME")), os.environ["CONTEXT_DETECTIVE_UPLOAD_DIRECTORY"], discovery, store)
    while True:
        with factory() as session:
            claimed = claim_job(session)
        if not claimed:
            time.sleep(float(os.getenv("CONTEXT_DETECTIVE_WORKER_POLL_SECONDS", "2")))
            continue
        investigation_id, token, _ = claimed
        try:
            report, error = runner.run(investigation_id, token)
        except Exception:
            logging.exception("Stored retrieval processing failed")
            report, error = None, {"code": "pipeline_not_implemented", "message": "Processing is not available yet."}
        with factory() as session:
            finish_job(session, investigation_id, token, report, error)

if __name__ == "__main__":
    main()
