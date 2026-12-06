# SIGNOVA Backend Core (Step 06)

Platform foundation for the SIGNOVA bidirectional sign-language communication backend:

- **Primary language pair**: Egyptian Sign Language (`ESL`) <-> Egyptian Arabic (`ar-EG`)
- **Secondary language pair**: American Sign Language (`ASL`) <-> English (`en`)
- **Research isolation (ADR-001)**: `ArSL` tracks must be explicitly tagged `is_research_only=true` and cannot be aliased or promoted as `ESL`.

## Isolated Dependencies

Backend dependencies are kept separate from CV/ML dependencies (`torch`, `mediapipe`, `opencv`):

- Runtime: `backend/requirements.txt`
- Development/Testing: `backend/requirements-dev.txt`

Pinned versions verified in `.venv`:

- `fastapi==0.165.2`
- `pydantic==2.14.4`
- `pydantic-settings==2.16.4`
- `uvicorn==0.55.0`
- `httpx2==2.18.0`
- `starlette==1.10.0`

## Run Locally

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Endpoints

- `GET /openapi.json` — OpenAPI 3.1 schema
- `GET /docs` — Swagger UI
- `GET /api/v1/health` — Liveness probe
- `GET /api/v1/ready` — Readiness probe (reports explicit `not_configured` states for unimplemented downstream providers)
- `POST /api/v1/sessions` — Create communication session
- `GET /api/v1/sessions/{session_id}` — Retrieve active session
- `DELETE /api/v1/sessions/{session_id}` — Delete session

## Run Backend Tests

```bash
pytest -p no:cacheprovider backend/tests
```
