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
