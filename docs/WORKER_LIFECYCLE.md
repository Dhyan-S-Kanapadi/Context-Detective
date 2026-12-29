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

- The dedicated worker CLI now limits each claimed attempt to 600 seconds
  by default (set `CONTEXT_DETECTIVE_WORKER_ATTEMPT_SECONDS` in the worker
  process environment to an integer 60–3600). The budget starts immediately
  after claim and covers processing, terminal commit and heartbeat shutdown,
  including during drain. A separate watchdog exits the entire worker with
  status **75** if the budget expires, even when lease renewals are succeeding.
  It never clears the token, marks an unconfirmed report complete, or stops
  the heartbeat while leaving the inference thread running. Ordinary
  completion cancels and joins the watchdog before another claim.
- An exit 75 is an interrupted attempt, not an immediate investigation
  failure. The last granted lease remains live (at most the normal lease
  duration from its last successful renewal); a replacement worker recovers
  it only after expiry and the database fences its old token. A terminal
  COMMIT racing the exit may already have succeeded; don't manually reset it.
  After repeated interrupted attempts the existing attempt limit applies.
  Compose health does not restart an exited worker. Inspect its exit code
  and restart deliberately, or configure a deployment supervisor with
  bounded retries and process-group cleanup. Do not restart blindly after a
  failed provider call or run duplicate non-idempotent actions.
- This is an in-process watchdog, not an independent OS-enforced deadline:
  a suspended process, native code retaining the Python GIL, or an OS stall
  can prevent the watchdog from running. The heartbeat then cannot establish
  fresh readiness indefinitely; the lease expires without renewal. Model
  initialization happens before claim and has no per-attempt deadline.
  An external process supervisor is still needed for startup/whole-process
  hangs and orphaned subprocess cleanup. No claims about actual model
  inference latency or cancellation of an already-sent provider call.

## Local tests

Run on an isolated, migrated PostgreSQL/pgvector test database with no
unrelated workers/jobs. The lifecycle tests use synthetic rows, a separate
Python worker process and deterministic injected test runner; no network
providers or real user inputs. They exercise the actual main signal handler,
poll loop, heartbeat and real database claims/terminal commits. SIGTERM
and SIGINT are tested on POSIX; forced SIGKILL waits for natural expiration.
Separate actual worker tests also simulate a blocked runner and a blocked
terminal operation with successful lease renewals, then show exit 75,
readiness rejection, natural expiry/reclaim and stale-token fencing. A fast
completed attempt cancels its deadline and survives an otherwise-expired
timer. See [BACKEND_VALIDATION.md](BACKEND_VALIDATION.md) for the fresh test
path. Windows/container execution, independent process supervision,
sustained queue throughput and production observability remain launch gates.

```bash
cd apps/api
python -m pytest tests/test_worker_lifecycle.py tests/test_worker_configuration.py tests/test_worker_retrieval_postgres.py tests/test_local_evidence_stack.py -q
```
