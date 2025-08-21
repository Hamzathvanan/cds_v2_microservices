# CDS V2 — Microservices Architecture (FastAPI + Nginx + Redis + Chroma)

This repository is a **ready-to-run scaffold** for your Clinical Decision Support (CDS) V2, redesigned as a **microservices** system with clean separation of concerns and future-proofing for RAG.

## High-Level Architecture

```
+-------------------+         +------------------+
|   Client / UI     |  --->   |   API Gateway    | (/api/*, /auth/*)
+-------------------+         +------------------+
                                     |
                                     v
+--------------+   +--------------------+   +------------------+
| Auth Service |   |  Suggestion API    |-->|  Validation Svc  |
| (JWT)        |   |  (Orchestrator)    |   +------------------+
+--------------+   |  - Caching (Redis) |
                    |  - Optional RAG    |   +------------------+
                    +---------|----------+-->|   Model Service   |-- OpenAI
                              |              +------------------+
                              v
                        +-----------+
                        | RAG Svc   |-- Chroma (embeddings)
                        +-----------+
                              ^
                              |
                        +-------------+
                        | Prompt Svc  |
                        +-------------+
```

- **Auth Service**: Issues JWTs.
- **API Gateway (Nginx)**: Single entry point; proxies `/auth/*` and `/api/*`.
- **Suggestion API**: Orchestrates prompt → model → validation, optional RAG enrichment, Redis caching.
- **Prompt Service**: Builds prompts for generation, validation, and refinement.
- **Model Service**: Wraps OpenAI calls; configurable models.
- **Validation Service**: Builds validation prompt and evaluates response via Model Service.
- **RAG Service**: Ingests/query documents using **Chroma** + OpenAI embeddings.

> Swap components easily (e.g., use NATS/Kafka later, or add a Service Mesh).

## Prerequisites

- Docker & Docker Compose
- An OpenAI API key

## Quick Start (Local)

1. **Download / Clone** this folder.
2. Copy `.env.example` → `.env` and fill values:
   ```bash
   cp .env.example .env
   # Set OPENAI_API_KEY, choose models, etc.
   ```
3. **Build & run**:
   ```bash
   docker compose --env-file .env up -d --build
   ```
4. **Get a token**:
   ```bash
   curl -s http://localhost:8080/auth/token -X POST      -H "Content-Type: application/json"      -d '{"username":"admin","password":"admin123"}'
   # -> {"access_token":"<JWT>","token_type":"bearer"}
   ```
5. **(Optional) Ingest docs into RAG**:
   ```bash
   curl -s http://localhost:8080/api/../ # RAG is internal; call service directly:
   docker compose exec rag_service      curl -s http://localhost:8000/ingest -X POST -H "Content-Type: application/json"      -d '{"documents":[{"id":"doc1","text":"Basic lab interpretation guidelines for Sri Lanka."}]}'
   ```
6. **Call CDS suggestion**:
   ```bash
   TOKEN=<paste JWT>
   curl -s http://localhost:8080/api/v2/suggestions -X POST      -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json"      -d '{
           "emr": {"patient":{"age":45,"gender":"female","country":"Sri Lanka"}, "tests":[{"name":"CBC","wbc":3.5}]},
           "use_rag": false
         }' | jq .
   ```

### Health Checks
- Gateway: `http://localhost:8080/` (no UI)
- Auth: `http://localhost:8080/auth/health`
- Suggestion API: `http://localhost:8080/api/health`

## Service Details

### 1) Auth Service
- Endpoint: `POST /auth/token` (basic username/password -> JWT)
- Env:
  - `JWT_SECRET` — shared secret
  - `AUTH_USERNAME`, `AUTH_PASSWORD`
- Libraries: `pyjwt`

### 2) Prompt Service
- Endpoints:
  - `POST /build`
  - `POST /build_validation`
  - `POST /build_refine`

### 3) Model Service
- Endpoints:
  - `POST /generate`
  - `POST /validate` (uses the validation model)
- Env:
  - `OPENAI_API_KEY`
  - `PRIMARY_MODEL` (default: `gpt-4o`)
  - `VALIDATION_MODEL` (default: `gpt-4o-mini`)
- Swap in Azure/OpenAI-compatible providers by changing client code.

### 4) Validation Service
- Endpoint: `POST /validate` — orchestrates validation prompt + model call.
- Returns normalized JSON: `{is_valid, issues[], confidence}`.

### 5) RAG Service
- Endpoints:
  - `POST /ingest` — add documents
  - `POST /query` — semantic search (k results)
- Env:
  - `CHROMA_DIR` (persistent volume)
  - `EMBED_MODEL` (default: `text-embedding-3-small`)

### 6) Suggestion API (Orchestrator)
- Endpoint: `POST /api/v2/suggestions`
- Flow:
  1. Optional RAG query (add `_rag_contexts` to EMR)
  2. Build prompt (Prompt Service)
  3. Generate (Model Service)
  4. Validate (Validation Service via Model Service)
  5. If invalid → build refine prompt → re-generate → re-validate
  6. Cache response in Redis (12 hours)
- Env:
  - `PROMPT_URL`, `MODEL_URL`, `VALIDATION_URL`, `RAG_URL`
  - `REDIS_URL`
  - `JWT_SECRET` (for verifying tokens)

## Production Notes

- Replace Nginx with **Kong**/**Traefik** for rate limits/JWT plugins, or add **Istio** for a mesh.
- Move secret management to **Vault** or cloud secret managers.
- Add **PostgreSQL** to persist audit logs of EMR/LLM responses.
- Centralized logging & traces: OpenTelemetry → Tempo/Loki/Prometheus/Grafana.
- Use a **message bus** (NATS/Kafka) for async workflows if needed.
- Add a **policy engine** (e.g., OPA) for fine-grained authorization if the system grows.

## Directory Layout

```
common_lib/
  pyproject.toml
  common_lib/
    __init__.py
    models.py
    auth.py
services/
  auth_service/
  prompt_service/
  model_service/
  validation_service/
  rag_service/
  suggestion_api/
  gateway/
docker-compose.yml
.env.example
```

## FAQ

- **Why FastAPI?** Modern, type-safe, async-ready; easy to scale.
- **Why Chroma?** Lightweight vector DB that runs anywhere; swap to pgvector/Weaviate later.
- **Can we keep Flask?** Yes — but for microservices, FastAPI's typing and speed help.
- **Where to plug custom prompts?** Prompt Service templates — evolve them per domain.

---

**You can now extend each service independently** (e.g., add a new *Imaging Analysis* microservice and have Suggestion API orchestrate it). Enjoy!
