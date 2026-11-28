# API contract

`openapi.yaml` is the canonical API contract. It describes planned v1 investigation endpoints, but milestone 1 implements only `GET /health`.

Authentication and resource ownership are required for deployment. Local development does not treat client-provided user IDs as identity. `Idempotency-Key` documents planned user-scoped replay behavior; it is not implemented.

Fixtures are synthetic development examples, never fact checks. Validate the OpenAPI document and fixtures from `apps/api`:

```powershell
python -m pytest tests/test_contract.py
```

No confidence percentage is part of the initial report model. Timestamps use timezone-aware RFC3339 date-times.
