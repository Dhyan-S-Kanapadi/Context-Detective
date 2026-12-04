# Local manifest ingestion

Run the executable CLI from `apps/api`:

```powershell
python -m app.ingestion --manifest ..\..\examples\manifest.synthetic.json --import-root <input-root> --storage-root <evidence-storage-root> --visibility public --dry-run
python -m app.ingestion --manifest ..\..\examples\manifest.synthetic.json --import-root <input-root> --storage-root <evidence-storage-root> --visibility public --database-url $env:POSTGRES_TEST_DATABASE_URL
```

For a private import, add `--visibility private --owner <trusted-owner-scope>`.
Visibility and owner are trusted CLI configuration; manifests cannot set them.

## Manifest v1

The root object has exactly `schema_version: 1` and a bounded `records` array.
Each record requires `source_identity`, `source_url`, `title`, and a relative
`article_path`. It may include ordered `images` (`path` plus optional `caption`),
timezone-qualified `publication_at`/`event_at`, and object-shaped `provenance`
or `license_metadata`. Unknown fields are rejected. Source URLs are provenance
only and are never fetched.

`source_identity` is stable within the trusted `(owner, visibility)` scope.
An unchanged record fingerprint reuses the source and writes no files. A changed
fingerprint keeps the source ID, atomically replaces passages/image metadata,
and leaves old original files for manual garbage collection. The fingerprint
covers article bytes, ordered image bytes/captions, relevant metadata, and the
`manifest-char-1000-v1` chunking version. Article originals are stored under a
generated key recorded in source provenance; passages are deterministic,
ordered 1,000-character chunks.

Create synthetic inputs matching the tracked example (do not commit generated
inputs or storage):

```powershell
New-Item -ItemType Directory -Force .\scratch\manifest-input | Out-Null
Set-Content -NoNewline .\scratch\manifest-input\article.txt 'Synthetic local article evidence.'
python -c "from PIL import Image; Image.new('RGB',(2,2),'red').save(r'scratch/manifest-input/image.png')"
Copy-Item .\examples\manifest.synthetic.json .\scratch\manifest-input\manifest.json
```

Dry-run reads and validates only: it does not create the storage root, staging
files, final files, database rows, or network requests. Imports are per-record,
not batch-atomic. Known rejected transactions compensate their newly finalized
files. Uncertain commit outcomes retain files and append a content-free entry
to `.reconciliation-needed.jsonl`; reconciliation and garbage collection are
manual operations.
