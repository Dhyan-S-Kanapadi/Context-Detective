# Worker drain and crash recovery

Applies to the local default and evidence worker; no public HTTP schema,
provider permissions, or verdict rules change.

- SIGTERM/SIGINT requests a drain, including during model initialization.
  Idle polling checks for shutdown at most every 250 ms; a job already
  claimed (including one whose claim transaction was in flight when the
  signal arrived) is allowed to finish. No next claim starts after drain is
  observed. The heartbeat continues through terminal commit.
- A transient heartbeat database error is retried on the next 15-second
  tick. Renewal and finish still require the live token and unexpired
  lease. If a heartbeat cannot stop within five seconds after the runner
  and terminal transaction finish, the worker exits instead of starting
  a new job with an old heartbeat still active.
- Base Compose specifies a 120-second stop grace period, inherited by the
  evidence overlay. This is a supervisor deadline, **not** a guarantee
  that a model, DNS request or database call completes in 120 seconds.
  Use an equivalent stop budget when configuring a deployment supervisor.
  Do not delete uploads, reset running jobs manually, or reset attempts
  when stopping an instance.
- After an abrupt death, a valid lease remains exclusive until expiry.
  The replacement worker selects oldest available queued/expired work,
  including running jobs with no expiry, skipping rows locked by other
  processes. Attempts increase and a new token fences the old attempt.
  Exhausted jobs fail safely after their lease is no longer valid.
  Acquisition, renewal and finalization use PostgreSQL time; intermediate
  pipeline checks still require synchronized host/database clocks.
- A job can repeat computation after crash/reclaim. This is **at-least-once
  processing** rather than exactly-once execution. Do not assume a lost
  network call was cancelled or automatically repeat a non-idempotent
  external action. Existing consent and lease checks remain in force.

## Local tests

Run on an isolated, migrated PostgreSQL/pgvector test database with no
unrelated workers/jobs. The lifecycle tests use synthetic rows, a separate
Python worker process and deterministic injected test runner; no network
providers or real user inputs. They exercise the actual main signal handler,
poll loop, heartbeat and real database claims/terminal commits. SIGTERM
and SIGINT are tested on POSIX; forced SIGKILL waits for natural expiration.
Windows container execution, AWS process supervision, database connection
timeouts, sustained queue throughput, ongoing worker readiness and
production observability remain separate launch gates.

```bash
cd apps/api
python -m pytest tests/test_worker_lifecycle.py tests/test_worker_configuration.py tests/test_worker_retrieval_postgres.py tests/test_local_evidence_stack.py -q
```
