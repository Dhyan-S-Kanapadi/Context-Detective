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
CLIP model cache as for stored retrieval. At most five leads are fetched, and
accepted web sources are stored privately for the investigation owner. Sources
are untrusted and do not establish a verdict. New sources are not yet embedded
or ranked in the current investigation's stored-retrieval artifact.

The SerpApi Lens adapter is separate and accepts an already-public image URL;
it never publishes uploaded images. Calling it sends that URL to SerpApi.
Configure the provider key locally, and do not log request URLs since SerpApi
requires its key in the query string. No live provider call has been verified.
