# Private worker readiness (Linux containers)

The worker has a private local file probe instead of a new HTTP listener or
shared API route. Compose sets
`CONTEXT_DETECTIVE_WORKER_STATUS_FILE=/tmp/context-detective-worker/status.json`
and runs `python -m app.worker_health` every 15 seconds (5-second probe
timeout, three failures, 180-second startup grace). The evidence overlay
inherits it and keeps its network private. Native Linux processes can opt
in with an absolute file in an owner-controlled directory. Use a **unique
directory per worker process/container**, not a shared volume; Windows
native process identity is not supported. Docker Desktop's Linux
containers use the Linux implementation.

The atomic, bounded status snapshot contains only a format version,
Linux process/boot identity, a monotonic timestamp and a state. It does not
contain investigation IDs, leases, user data, claims, provider keys,
database connection data, or filesystem paths. The probe does not require
a database login, make provider calls, or open HTTP ports. It returns
exit 0 with `worker ready` or exit 1 with `worker not ready`.

| State | Readiness | What it establishes |
| --- | --- | --- |
| starting | No | Initialization is in progress; no successful queue work yet. |
| idle | Yes, at most 90s since last observation | Recent successful queue poll or terminal transaction. |
| working | Yes, at most 45s since last observation | Recent successful claim or lease renewal. |
| degraded | No | Claim ownership/heartbeat/finalization is not confirmed. |
| draining, stopped, failed | No | No new work should be expected from this process. |

Fresh healthy state is updated only after successful database work.
A transient renewal exception marks degraded; a later successful
renewal may restore working. The database continues to fence expired or
replaced lease tokens. During an active drain, the next heartbeat or
terminal operation records draining; a signal does not do filesystem
work in its handler. Shutdown may therefore take a heartbeat interval
plus a delayed database operation to become visible; after exit,
process identity independently rejects the old record. A process paused
by SIGSTOP, exited, PID-reused, wrong-boot, missing/invalid/stale record,
or future timestamp fails closed. A status-write error does not abandon
an in-flight job; it attempts to invalidate the old record, which may
remain readable until it expires if even that invalidation fails.

**This is queue/lease readiness, not a measure of model progress or
accuracy.** A model call could remain stuck while its heartbeat continues
successfully until the separately configured attempt watchdog exits the
worker. This probe itself does not enforce an inference deadline, certify
external-provider health, act as an API readiness endpoint, or restart
the worker by itself. Compose marks container health; restart and
orchestration policy must be explicitly chosen for deployment.
An idle worker's database may fail immediately after its last observation;
the freshness budget limits, but cannot eliminate, that detection lag.
See [WORKER_LIFECYCLE.md](WORKER_LIFECYCLE.md) and
[RUNTIME_DATABASE.md](RUNTIME_DATABASE.md).

## Local verification

From an isolated migrated PostgreSQL environment with
`POSTGRES_TEST_DATABASE_URL`, run:

```bash
cd apps/api
python -m pytest -q tests/test_worker_health.py tests/test_worker_lifecycle.py tests/test_local_evidence_stack.py
```

Tests check the status schema/freshness/identity bounds, CLI behavior,
and real separate Linux worker processes with a synthetic blocked runner,
including transient renewal failure then recovery, SIGTERM drain, paused
worker and SIGKILL detection. No external providers or user uploads.
Compose config can be inspected using
`docker compose -f compose.yaml -f compose.evidence.yaml config`.
Actual image builds/container execution, sustained throughput, independent
model validation, ongoing alerting and AWS deployment remain open.
