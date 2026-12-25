# Web discovery

Web discovery is disabled by default. Enable only where investigation owners
have authorized their original claims being sent to Tavily:

```powershell
$env:CONTEXT_DETECTIVE_STORED_RETRIEVAL_ENABLED = "true"
$env:CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED = "true"
$env:TAVILY_API_KEY = "<set locally; do not commit>"
$env:CONTEXT_DETECTIVE_EVIDENCE_DIRECTORY = "<shared private evidence directory>"
```

Configure `DATABASE_URL`, `CONTEXT_DETECTIVE_UPLOAD_DIRECTORY`, and the local
CLIP model cache as for stored retrieval. The worker validates required settings
before loading the model. Enabling web
discovery without stored retrieval, a Tavily key, or an evidence directory
causes startup to fail with the missing setting names, without printing values.
At most five leads are fetched, and accepted sources are stored privately for the
investigation owner. Sources
are untrusted and do not establish a verdict. New sources are embedded locally
and matching results are recorded in a separate internal `web_retrieval`
artifact after a lease check. Candidate limits can exclude a discovered source;
the previous stored-retrieval artifact remains unchanged.

The SerpApi Lens adapter is separate and accepts an already-public image URL;
it never publishes uploaded images. Calling it sends that URL to SerpApi.
Configure the provider key locally, and do not log request URLs since SerpApi
requires its key in the query string. No live provider call has been verified.
