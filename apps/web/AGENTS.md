# Frontend guidance

`apps/web/` is frontend-owned. Do not casually edit backend code or shared contracts. Use the typed API client and contract fixtures, and identify development mock mode clearly. Never expose provider credentials in browser bundles.

Cover loading, failure, missing-evidence, and every verdict state. Clean up polling, render sources safely, and provide accessible controls.
