# Context Detective

Multimodal evidence verification using image and text retrieval.

Status: local evidence-first backend beta. Public reports deliberately abstain; no production deployment.

For the optional offline CLIP/NLI/OCR worker on Windows or Linux, see [local evidence stack](docs/LOCAL_EVIDENCE_STACK.md).

For the one-command Linux backend release check (fresh PostgreSQL, strict test skips, real process smoke and Compose rendering), see [isolated validation](docs/BACKEND_VALIDATION.md).

## Local foundation

The lightweight default supports health and the investigation API/job foundation. Evidence worker features require explicit opt-in; the contract lives in `contracts/openapi.yaml`.

```powershell
# Backend without Docker (Python 3.11+)
cd apps/api
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000

# In another shell: tests and contract/fixture validation
python -m pytest

# From the repository root: API plus PostgreSQL with pgvector
docker compose up --build
docker compose config
docker compose down  # stops services and retains the database volume
```
