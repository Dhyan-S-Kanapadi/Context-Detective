# Evidence storage transaction policy

Original evidence bytes are staged and finalized under unique operation-owned
storage keys before their metadata transaction commits.

- An error before `COMMIT`, or a PostgreSQL `IntegrityError`, is a confirmed
  rejected transaction: only that operation's finalized keys are removed.
- Any other error from `COMMIT` is uncertain. The files are retained and a
  content-free entry containing the operation ID, storage keys, and exception
  class is appended to `.reconciliation-needed.jsonl` in the storage root.

The reconciliation ledger is independent of the failed database transaction.
Automatic reconciliation is not implemented. Retained files can therefore be
orphans after an uncertain outcome and require an operator to reconcile them
against database evidence metadata.

## Inspect retained evidence after an uncertain outcome

The ledger is a best-effort record, not a complete record of every crash or
retained original. A process dying before the append or a failed append may
leave an original without an entry. It also does not cover user uploads.
Keep the ledger and use the full storage audit for broader integrity checks.

From `apps/api`, with a trusted, quiescent evidence root and an authorized
local read-only PostgreSQL role, supply DATABASE_URL via the environment:

```bash
python -m app.storage_reconciliation --evidence-root /path/to/evidence
```

This read-only command bounds the complete ledger to 1 MiB, 1,000 records and
1,000 distinct generated keys. Malformed, partial, oversized or unsafe ledger
files fail the entire command; no partial absence conclusions. It reads at
most 10,000 current references in a repeatable-read, read-only DB transaction
and matches both article and image keys, checking the referenced bytes against
every observed matching digest using the existing bounded integrity verifier.
Multiple ledger lines for one key are grouped without rewriting the ledger.
It reports only generated keys, line numbers, counts, and file status, not
the operation IDs, exception strings, source text, owner or database URL.

- `referenced_verified`: all observed exact references verify their bytes.
- `referenced_needs_review`: at least one observed reference does not verify.
- `no_reference_observed`: no exact current reference in the complete bounded
  snapshot; not proof the original transaction failed or that deletion is safe.
- `reference_indeterminate`: absence cannot be assessed because enumeration
  was incomplete or an invalid legacy key could alias the original.

A separate presence observation is not verification for unreferenced originals.
Neither the storage filesystem nor the ledger shares the database snapshot;
quiesce writers and take a paired recoverable backup before any manual
remediation. A missing/empty ledger is explicitly not a clean audit.
Exit 0 means all tracked keys had verified observed references and reference
enumeration was complete; 2 means missing/empty ledger or review required; 1
means the command failed. No files, ledger rows or database rows are mutated;
there is no automatic repair, resolution or deletion authorization.
