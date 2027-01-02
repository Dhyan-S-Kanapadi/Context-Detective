# Opt-in local evidence stack (Windows / Linux)

This is a **local development beta**, not a production launch or a verified
misinformation classifier. It enables CPU CLIP retrieval, validated evidence
citations, offline NLI and English screenshot OCR in the worker. Reports
intentionally return `insufficient_evidence`; text entailment and retrieval
similarity are not factual or visual proof. The ordinary lightweight Compose
configuration keeps optional worker paths disabled.

## 1. Prerequisites and model setup

Use an x86-64 CPU with AVX2 (the pinned quantized NLI artifact is AVX2),
recent [Docker Desktop with Linux containers](https://docs.docker.com/compose/install/)
or Docker Engine/Compose v2, Python 3.11+ (3.12 recommended), and sufficient
memory and several GB of disk for the CPU wheel/image, model cache and
PostgreSQL volumes. A GPU and paid inference/search accounts are not required.
Initial package/image/model downloads do need internet. They are one-time
explicit setup, not runtime downloads.

From the repository root in PowerShell (use `python3` instead of `py -3.12`
on Linux if appropriate):

```powershell
py -3.12 apps/api/app/pinned_models.py --root models --download
py -3.12 apps/api/app/pinned_models.py --root models
docker compose version
```

The setup script downloads only 12 named artifacts from two fixed model
repository revisions, roughly 700 MB total. Each transfer has a size bound
and an expected SHA-256; CLIP assets and the ONNX model also have exact
byte counts. Only HTTPS from the official Hugging Face host or its HTTPS
`*.hf.co` artifact CDN is accepted. Verified files are reused without network
access. Partial or mismatched downloads are never installed. If an existing
file has a mismatched digest or the directory includes alternate weights,
preserve or move it outside the dedicated `models` directory, then rerun
the explicit setup; the installer will not overwrite it. Use a local
filesystem supporting hard links (e.g. NTFS/ext4) for atomic no-replace
publication. Model files are Git-ignored and must not be committed.

The worker image installs CPU PyTorch 2.7.1 from its official CPU index,
SentenceTransformers 5.1.2, Transformers 4.57.3, ONNX Runtime 1.32.0 and
tokenizers 0.22.2, together with Debian's
[Tesseract OCR and English data packages](https://tesseract-ocr.github.io/tessdoc/Installation.html).
The direct ML versions and model bytes are pinned; the base image tag,
remaining Python transitives and distro packages are not a complete
immutable image lock. The OCR adapter records the actual installed engine
and language-data digest. See [the OCR guide](LOCAL_OCR.md) for limits.

### Model-runtime privacy

[ONNX Runtime 1.32's official privacy documentation](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/Privacy.md)
describes telemetry enabled by default on supported native builds. Calling
the Python disable function alone may occur after initialization. The
application therefore sets `ORT_DISABLE_TELEMETRY=1` and
`HF_HUB_DISABLE_TELEMETRY=1` at package startup, before optional model
libraries import. Both are explicitly set in the evidence image, isolated
Compose worker, and backend validation environment. Native local NLI also
retains the runtime disable call as defense in depth. Local model adapters
refuse startup if ONNX Runtime or Hugging Face Hub was already imported
before the application's privacy initialization, or if either setting
has since changed. In that case restart a fresh worker process; do not
try to undo initialization in place.

The official variable applies to the cross-platform 1DS telemetry backend;
legacy Windows ETW behavior is different. It is not proof that every
dependency is offline. Keep the worker's internal-only network and require
independent outbound network enforcement on a production host. Do not run
the local verifier in a process that permits unconsented telemetry.

## 2. Start the isolated development stack

Use a separate Compose project so the ordinary local volumes are not reused.
If another local instance already occupies ports 5432 or 8000, stop that
instance first (do not delete its data). The API binds host port 8000 and
the database binds 5432 on loopback only.

```powershell
$Compose = @('-p','context-detective-evidence','-f','compose.yaml','-f','compose.evidence.yaml')
docker compose @Compose config
docker compose @Compose up --build -d
docker compose @Compose ps
docker compose @Compose logs worker
Invoke-RestMethod http://127.0.0.1:8000/health
```

Wait for the worker's `Offline evidence worker ready` message before sending
a job. This message confirms model initialization, not an ongoing readiness
probe; the API health endpoint alone does not establish worker readiness.
The DB migration service must complete first. The first model initialization
can take time. A bad or missing model, unsupported CPU, or missing English
OCR must fail startup rather than silently switch to an online provider.

The worker is attached only to an [internal Compose network](https://docs.docker.com/reference/compose-file/networks/),
shared with the database, and does not publish a port. Models are bound
read-only; uploads and original evidence are separate persisted volumes.
The API and worker share the upload volume. External text and image search
are explicitly disabled and rejected if configured in this offline mode.
Verified CLIP uses the exact local snapshot with no alternate unpinned
weights, remote code or model fetching; NLI loads its pinned bytes. This
is local shared development access, not isolation between real users.

## 3. Try a local investigation

With any locally held supported PNG/JPEG/WebP under the upload limits,
submit a claim through the loopback API. An empty knowledge base may return
no source candidates; that is expected, not a failed truth judgement.
Use a file you are comfortable storing in the local dev volume.

```powershell
curl.exe -F "claim=This is a local test claim" -F "image=@C:\path\to\test.png" http://127.0.0.1:8000/api/v1/investigations
# Copy the investigation_id in the returned JSON:
Invoke-RestMethod http://127.0.0.1:8000/api/v1/investigations/PASTE_ID_HERE
```

Poll for completed or failed status; inspect the evidence/limitations in
the completed report. The returned image/text candidate is not a truth
verdict. Do not upload private material to a publicly exposed development
instance.

### Optional synthetic corpus (only in the dedicated test project)

Generate a new example directory without overwriting any existing files;
its image is a solid red square and source text is explicitly synthetic.
Import and embed using the exact offline worker image and its local evidence volume:

```powershell
py -3.12 scripts/create_local_demo.py data/offline-demo
$Demo = (Resolve-Path data/offline-demo).Path
docker compose @Compose run --rm --no-deps --volume "${Demo}:/import:ro" worker python -m app.ingestion --manifest /import/manifest.json --import-root /import --storage-root /app/runtime/evidence --visibility public
docker compose @Compose run --rm --no-deps worker python -m app.embed_cli --storage-root /app/runtime/evidence --visibility public --source-identity synthetic-example-001
curl.exe -F "claim=This synthetic example contains a red square" -F "image=@data/offline-demo/image.png" http://127.0.0.1:8000/api/v1/investigations
```

For trusted evidence you actually intend to use, prepare your own manifest
and source files according to [ingestion documentation](LOCAL_MANIFEST_INGESTION.md).
Choose visibility and owner deliberately; never import sensitive originals
as public. In the local shared development mode, private scope's owner is
`local-development-user`. Synthetic sources are deliberately not inserted
automatically into any existing project DB. Local stored evidence is not
a fact-check labels dataset.

## 4. Stop, troubleshoot and next gates

```powershell
docker compose @Compose logs --tail 100 worker
docker compose @Compose logs migrate
docker compose @Compose down
```

Plain `down` retains volumes and evidence; do not use `down -v` unless
you have deliberately decided to delete those local records.
- Missing cache: run the verification/setup commands again (see above).
- ONNX/CPU error: verify x86-64 AVX2 CPU support and Linux container mode.
- Worker exited: inspect its startup log; the health endpoint is only API health.
- Empty candidates: import permitted corpus originals, run `app.embed_cli`,
  then start a new investigation.
- Need network discovery? This profile deliberately prohibits it. The separate
  optional Wikimedia/Tavily/image-discovery paths require per-investigation
  explicit authorization before disclosure. See [web discovery](WEB_DISCOVERY.md).
- Do not deploy this profile publicly. Shared development auth, DB credentials,
  actual provider/user-consent integration, retention, rate limits, runtime
  resource restrictions and representative quality evaluation must be addressed.

## Verification

Run unit and isolated PostgreSQL integration tests using the normal repository
test guidance. The separate `apps/api/tests/offline_evidence_process_smoke.py`
requires a newly migrated empty loopback PostgreSQL DB named
`context_smoke_<unique>`, pinned model directories, local Tesseract and a
new disposable storage directory. It uses real ingestion and embedding CLIs,
a real Uvicorn API plus separate worker, a synthetic source and screenshot,
and no external discovery. It checks actual original bytes, OCR text,
retrieved citation, real NLI artifact and abstaining public report.

### Measured local verification (2026-12-29)

- Real initial explicit download installed all 12 public artifacts
  (702,792,665 bytes); SHA-256 verified. A second run reused every asset and
  verify-only succeeded without downloads.
- Official Docker Compose v2.40.3 successfully rendered the merged
  configuration. Inspected effective worker-only internal network, read-only
  model mount, explicit provider disables, and loopback host ports.
- Actual separate Uvicorn and worker processes against fresh migrated
  PostgreSQL 16.2/pgvector, using the exact verified local snapshot,
  CPU dependency versions above, actual Tesseract 5.5.0 and local NLI.
  Real manifest ingestion and embedding CLIs seeded the synthetic original.
  HTTP submission completed with exact OCR phrase, original-byte equality,
  local cited passage and verification proposal, with external discovery off
  and public verdict insufficient_evidence.
- Full fresh PostgreSQL migration-head regression with both real NLI models:
  **454 passed**, two preexisting jsonschema deprecation warnings.
- Docker daemon and Docker Desktop were not installed in the verification
  environment, so image build/container network behavior and Windows startup
  have not been exercised. Config validation and actual local process smoke
  do not replace that deployment check.
