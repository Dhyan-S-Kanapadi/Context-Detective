# Context Detective

Multimodal evidence verification using image and text retrieval.

Status: milestone 1 foundation; only the local health endpoint is implemented.

## Local foundation

Milestone 1 implements only `GET /health`; planned investigation endpoints live in `contracts/openapi.yaml`.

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
