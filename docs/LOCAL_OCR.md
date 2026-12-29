# Local screenshot OCR

Context Detective can optionally extract printed English text from an uploaded
image using the local [Tesseract 5 OCR engine](https://tesseract-ocr.github.io/tessdoc/)
(Apache-2.0) and the installed `eng.traineddata` language file. OCR is
disabled by default, does not require a paid API or internet access, and is
not a check of factual truth or image authenticity.

## Configuration

Install Tesseract 5 and English language data on the worker computer using its
[official installation guidance](https://tesseract-ocr.github.io/tessdoc/Installation.html).
The ordinary development Docker image does **not** include the binary or
English data. The explicit [offline evidence stack](LOCAL_EVIDENCE_STACK.md)
installs these dependencies in its separate worker image. Ensure the ordinary stored-retrieval model cache and
configuration are available, and enable:

```powershell
$env:CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED = "true"
$env:CONTEXT_DETECTIVE_CONTEXT_REPORT_ENABLED = "true"
$env:CONTEXT_DETECTIVE_LOCAL_OCR_ENABLED = "true"
# Optional, trusted installation paths only:
# $env:CONTEXT_DETECTIVE_TESSERACT_EXECUTABLE = "C:\Program Files\Tesseract-OCR\tesseract.exe"
# $env:CONTEXT_DETECTIVE_TESSDATA_DIRECTORY = "C:\Program Files\Tesseract-OCR\tessdata"
```

Absent explicit paths, the worker resolves the installed executable from
PATH and the language-data directory from Tesseract's own language listing.
The executable and optional directory must be absolute trusted local paths.
If OCR is enabled but Tesseract 5 or English data is unavailable, startup
fails with a sanitized configuration explanation. An isolated individual
recognition failure or timeout is recorded as unavailable and original
claim/image retrieval can continue. With OCR off there is no executable
lookup or OCR artifact. For an actual CPU test in this cloud environment,
the installed version was 5.5.0 and the English language-data SHA-256
was `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`.
This is measured identity, not a downloaded dependency.

## Input, process and result boundaries

- The worker passes the **same decoded snapshot** of the bounded uploaded
  original that already passed its stored SHA-256, size, MIME and image
  integrity checks. OCR never reopens the uploaded file by a mutable path.
  The adapter downsizes the raster to at most four million pixels and
  2,400 pixels along either side, preserves aspect ratio with explicit
  rounding, composites transparency over white, converts to grayscale,
  and produces a fresh temporary PNG without source metadata.
- The local child executable uses fixed English, LSTM and single-block
  settings (documented in the [official command-line guide](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html)).
  Arguments are a list, no shell, no user-controlled executable arguments.
  The exact selected language file hash is recorded and revalidated before
  recognition. Private temporary file and command stderr are not exposed;
  the child receives only minimal basic platform environment variables and
  a single-thread OpenMP limit, not database or paid-provider credentials.
- The process output is read with a 32 KiB hard bound, the child is killed
  on an output-limit or timeout (12 seconds by default, maximum 30), and
  the temporary directory is removed. Raw output is decoded as UTF-8,
  control/format characters removed, whitespace collapsed and text limited
  to 2,000 characters and 300 words. The result records explicit
  truncation; no text is fabricated on failure. OCR remains limited to
  installed English and a basic printed-text layout, not an accuracy
  guarantee for handwriting, multilingual or complex screenshots.
- Only an investigation-scoped internal `upload_ocr` artifact stores
  bounded recognized text, its digest, original upload SHA-256, current
  attempt, engine/model/preprocessing identity, processed dimensions and
  outcome. No OCR text is returned as a public source citation or logged.
  Context report limitations distinguish usable unverified OCR from
  unavailable/empty recognition. This private derived data requires the
  same retention/owner controls as uploaded originals; production process
  resource restrictions and retention lifecycle remain open.

## Separate local retrieval stream

Recognized text is converted into a bounded local text query (maximum 32
embedding segments, batches of 16). The original user claim still drives
its own retrieval and, if authorized, external search. OCR **never becomes
the outbound search query**, never modifies the claim given to verification,
and is not an instruction to the application or provider. At most three
owner-visible local passage candidates are recorded in a separate
`ocr_retrieval` artifact keyed to the same upload hash/current attempt,
then added as secondary context after the claim and independent image
origin streams. Before either artifact is stored the job lease, owner,
claim and upload metadata are rechecked; a stale attempt cannot persist
OCR results. Retrieval failure does not convert into a definitive verdict.
Existing citation resolution remains the only way to link actual stored
source passages to a report.

OCR text is not automatically factual, not evidence that any screenshot
caption is true, and not evidence of image manipulation. Public verdicts
remain `insufficient_evidence`. No canonical API schema or frontend
implementation is changed.

## Reproducible checks

Run `python -m pytest tests/test_local_ocr.py tests/test_ocr_worker_postgres.py -q`
from `apps/api`, using the standard isolated PostgreSQL test setup; actual
Tesseract checks skip only if the optional local engine/language data is
missing. The synthetic screenshot contains an original printed test phrase;
blank recognition, timeout, oversized output, stale jobs, unchanged
original search query, owner isolation, and private OCR artifacts are tested.

For the actual combined local OCR/CLIP/NLI smoke, use a new, empty,
migrated loopback PostgreSQL database named `context_smoke_<unique>` and a
new disposable storage directory. The script loads pinned local model
assets and generates a synthetic screenshot and synthetic reference
passage; no user data or provider network request:

```bash
python tests/ocr_clip_worker_smoke.py \
 --model-cache ../../models/clip-cache \
 --nli-model ../../models/nli_deberta_xsmall \
 --work-dir /path/to/new/synthetic-smoke --confirm-disposable
```

### Measured local run (2026-12-29)

- Actual Tesseract 5.5.0 read the complete synthetic test phrase correctly,
  returned empty text for a blank raster, and its English model hash
  matched the recorded identity. Timeout and output-limit subprocess tests
  passed; changed language data failed closed.
- PostgreSQL worker tests verified private owner isolation, exact upload
  SHA and attempt, a separate owner-visible OCR query, unchanged original
  outbound claim, no public raw OCR artifact, no writes for an expired
  lease or changed claim, and safe claim retrieval on OCR timeout.
- Actual CPU Tesseract + pinned CLIP + pinned local NLI synthetic screenshot
  smoke completed through the API/worker/report, exact synthetic OCR text
  recognized, original upload SHA verified, a local OCR retrieval candidate
  and real NLI artifact persisted. No network calls. Public verdict remained
  `insufficient_evidence`.
- Full fresh PostgreSQL migration-head regression: **431 passed**, two
  preexisting jsonschema deprecation warnings. Focused OCR tests: 10 passed.
  These are integration/security/wiring checks, not representative OCR
  recognition or misinformation-detection accuracy.
