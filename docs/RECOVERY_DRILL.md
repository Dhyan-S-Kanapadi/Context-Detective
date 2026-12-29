# Quiesced database + original-file recovery drill

This is an optional **synthetic recovery integration check**, not a production
backup utility or a live database restore. It only uses two newly created
databases in the private, temporary PostgreSQL cluster started by the Linux
validation launcher. No production data, external providers, or model downloads.

From the repository root, using the environment and prerequisites in
[BACKEND_VALIDATION.md](BACKEND_VALIDATION.md):

```bash
python scripts/validate_backend.py \
  --pg-bin /path/to/postgresql/16/bin \
  --output /tmp/context-detective-recovery-001 \
  --recovery-drill
```

Use a new output directory. If needed, supply `--compose-bin` as documented
for the validator. PostgreSQL must include `pg_dump`, `pg_restore` and
pgvector. The full regression and default process smoke run first; the
optional recovery phase then:

1. Migrates a new source database, and reserves a separate, empty destination
   database. It uses fresh locally signed test JWTs and the actual API
   application to create two independent owner-scoped investigations, with
   the same idempotency key. Each owner receives its own private synthetic
   manifest containing an original article and image.
2. Ingests the evidence through the actual manifest pipeline, stores original
   bytes and embeds it with **synthetic deterministic 512-dimensional
   vectors**. Both owners intentionally have identical vectors. The normal
   worker runner completes the first job with an owner-visible citation
   and an abstaining report. The second remains queued.
3. Stops all synthetic writes, then copies both private storage roots and
   performs an actual PostgreSQL custom-format logical dump. It restores
   the dump into the empty destination in a single transaction with
   `--exit-on-error`, without dropping any existing schema and without
   restoring database roles/ACLs. It copies the paired original files from
   the backup to a new destination storage tree.
4. Checks migration version, exact SHA-256 and length for all six original
   files, read-only storage-audit results, signed API cross-owner 404s,
   unauthenticated 401, idempotent replay, exact preserved completed
   response, and queued-job state. It actually processes the restored
   queued job against restored vectors and evidence. The report must still
   abstain and cite only its owner's source.
5. Makes a separate disposable copy of the restored files, corrupts one
   upload without changing its length, and removes one article original.
   The read-only audit must detect the SHA-256 mismatch and missing file.
   The original good restore is checked again and left unchanged.

The validator records a recovery result in its private `summary.json` and
retains the synthetic dump, copied storage and diagnostic logs under
`recovery/`. It stops and removes the temporary database cluster.
Do not publish test logs or dump contents wholesale. Delete the local
synthetic output when finished. A failure or missing summary is not a pass.

## Production runbook requirements (not implemented)

Coordinate a backup window so API, worker, ingestion and operators cannot
mutate the paired original stores or database while copying them. A dump
taken while storage changes is not a valid cross-store snapshot merely
because PostgreSQL's own snapshot is consistent. A production design needs
secure versioned backups, separate access controls and encryption, retention
and deletion handling, documented recovery point/time targets, a verified
identity-provider and secret/configuration restoration process, storage
audit before serving, and a restoration rehearsal into a separately isolated
environment. Real PostgreSQL cluster roles, credentials, WAL/PITR,
cloud/object-storage replication, cross-host failure, scale, concurrent
snapshots and actual outage recovery are **not** covered by the same-host
synthetic drill. No public deployment or real-model accuracy is established.
