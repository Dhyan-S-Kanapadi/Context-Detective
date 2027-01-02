# Isolated Linux backend validation

Run this before proposing a backend release or PR. It checks the lightweight,
offline test path; it does not qualify real-model accuracy or launch Docker
containers. It requires Linux, an unprivileged user, Python 3.11+, PostgreSQL
16 binaries with the pgvector extension installed, and Docker Compose v2.
The Docker daemon does not need to be running.

From the repository root, in a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e 'apps/api[dev]' httpx2
python scripts/validate_backend.py \
  --pg-bin /path/to/postgresql/16/bin \
  --output /tmp/context-detective-check-001
```

If you have a standalone Compose v2 binary rather than the Docker plugin,
supply `--compose-bin /absolute/path/to/docker-compose`. The output directory
must not exist. Dependencies and PostgreSQL/Compose must be installed beforehand;
the validation command does not download model weights or call external APIs.
Package ranges remain in pyproject.toml; this is not a fully locked build.

The command runs:

1. Real Compose CLI rendering of both configurations, checking loopback ports,
   worker health check/drain grace, internal offline network and read-only model
   mount.
2. A new throwaway PostgreSQL cluster on an ephemeral loopback TCP port, with a
   random test-only password, no Unix listener and no caller DB/provisioning.
   A fresh test database is migrated to Alembic head.
3. The complete pytest suite and JUnit report. It rejects any unexpected skipped
   or xfailed case, failure or empty report. Exactly four documented, opt-in
   real-NLI tests are skipped when model assets are absent. No PostgreSQL tests
   may skip, even if pytest otherwise exits successfully.
4. A second newly migrated database for actual separate Uvicorn and worker
   processes, synthetic signed JWT users, exact original upload bytes, owner
   isolation, idempotency, safe default job failures and worker shutdown readiness.
5. Stop and remove only the new temporary PostgreSQL cluster. The output
   retains local synthetic logs, JUnit XML, Compose config and (on success)
   summary.json. Clean up the results directory when finished. If PostgreSQL
   cannot stop, the command fails and retains its private cluster instead of
   deleting live data.

The launcher does not reuse DATABASE_URL, POSTGRES_TEST_DATABASE_URL, model or
provider environment variables from the caller. All credentials used here are
throwaway. Never use this command to validate an existing customer database.
Structured smoke and recovery JSON stdout stays in the result log, while stderr warnings are retained in separate .stderr.log files; nonzero exit still fails validation. The log directory is private by default; do not publish logs wholesale.
Force-killing the launcher may prevent cleanup; inspect only the throwaway
cluster before manually stopping it. A nonzero exit or missing summary is a
failed check, not a pass.

Optionally add `--recovery-drill` to the same command to verify a paired logical
database and synthetic original-file restore. It creates two additional disposable
databases and checks restored citations, queued work and storage integrity. See
[RECOVERY_DRILL.md](RECOVERY_DRILL.md).

## What this does not prove

A passing run is a backend integration check, not a deployment. The four
real-model tests still require separately verified pinned model artifacts and
the actual opt-in evidence smoke documented in LOCAL_EVIDENCE_STACK.md.
The existing Windows Compose test path is documented separately; the Linux
launcher is not a replacement for real Windows/container execution. No public
identity provider, external discovery, decisive factual or visual verdict,
production load or AWS release is qualified by this validation.
