import os
import logging
import time
from .db import session_factory
from .worker import DefaultRunner, claim_job, finish_job

def main():
    factory = session_factory(os.environ["DATABASE_URL"])
    runner = DefaultRunner()
    if os.getenv("CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED", "false").lower() == "true":
        from .embeddings import ClipProvider
        runner = DefaultRunner(factory, ClipProvider(cache_folder=os.getenv("HF_HOME")), os.environ["CONTEXT_DETECTIVE_UPLOAD_DIRECTORY"])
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
