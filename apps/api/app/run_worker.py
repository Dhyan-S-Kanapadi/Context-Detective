import os
import time
from .db import session_factory
from .worker import DefaultRunner, claim_job, finish_job

def main():
    factory = session_factory(os.environ["DATABASE_URL"])
    runner = DefaultRunner()
    while True:
        with factory() as session:
            claimed = claim_job(session)
        if not claimed:
            time.sleep(float(os.getenv("CONTEXT_DETECTIVE_WORKER_POLL_SECONDS", "2")))
            continue
        investigation_id, token, _ = claimed
        report, error = runner.run(investigation_id)
        with factory() as session:
            finish_job(session, investigation_id, token, report, error)

if __name__ == "__main__":
    main()
