# thothcraft-brain — design

## Topology

```
apps ──HTTPS──► edge brain (LAN)            nodes ──MQTT──► edge brain
apps ──HTTPS──► cloud brain ──WSS tunnel──► edge brain (off-LAN path)
edge brain ──JWKS fetch / register / heartbeat──► cloud brain
```

## Code layout

| Path | Role |
|---|---|
| `server/main.py` | FastAPI app; router registration (to be gated by `server/profile.py`) |
| `server/v1/auth_oauth.py` | Google OAuth broker (PKCE), web sign-in `/v1/auth/google` |
| `server/endpoints/auth_endpoints.py` | legacy auth (password routes → 410), profile |
| `server/v1/app_compat.py` | omi-contract endpoints used by shipped apps |
| `server/v1/context*.py`, `server/sensors/` | evidence ingest, fusion, inference |
| `server/v1/chat.py` | chat agent |
| `server/v1/payments.py`, `subscriptions.py`, `plans.py` | billing |
| `server/db.py` | SQLAlchemy models; DSN from env (SQLite dev, Postgres prod) |
| `deploy/cloud/` | Railway service config |
| `deploy/edge/` | Docker Compose stack for the mini PC |

## Edge stack (deploy/edge/compose.yaml — target)

| Service | Image | Port |
|---|---|---|
| brain-edge | this repo, `BRAIN_PROFILE=edge` | 8080 / 8443 |
| postgres | `pgvector/pgvector:pg16` | 5432 |
| mosquitto | `eclipse-mosquitto:2` | 1883 |
| ollama | `ollama/ollama` | 11434 |
| litellm | `ghcr.io/berriai/litellm` | 4000 |
| whisper | faster-whisper server | 9000 |
| piper | piper HTTP | 5500 |
| ntfy | `binwiederhier/ntfy` | 2586 |
| syncthing | `syncthing/syncthing` | 8384 / 22000 |
| homeassistant | `ghcr.io/home-assistant/home-assistant` | 8123 |
| playwright | `mcr.microsoft.com/playwright` | — |
| searxng | `searxng/searxng` | 8888 |
| hub (optional) | `thothcraft-apps/web/hub` image | 3000 |

## Auth model

Cloud signs RS256 JWTs (`sub`, `email`, `role`, `plan`, `exp`); JWKS at
`/v1/auth/jwks.json`. Edge caches JWKS (24 h, refresh on unknown `kid`) and
validates locally. Node/edge tokens are separate HMAC-scoped tokens from
`/v1/edge/register`.

## Tunnel

Edge dials `wss://api.thothcraft.com/edge/tunnel` with its edge token. Frames:
`{"id", "method", "path", "headers", "body_b64"}` → `{"id", "status",
"headers", "body_b64"}`. Cloud routes `/{user}/edge/*` requests over the
user's live tunnel; 503 when none.

## Data ownership

| Data | Store |
|---|---|
| users, sessions, subscriptions, payments, usage metering, orgs, audit, device/node/edge registries | cloud Postgres |
| files index, captures, context graph, automation, spatial, faces, ML datasets, timeline, memories (pgvector) | edge Postgres |
| notes vault, password `.kdbx`, drives | filesystem on edge, Syncthing-replicated |

## Database

- **Cloud**: Railway `postgres` service (postgres:17-alpine, persistent
  volume, private networking). The brain reaches it at
  `postgresql://postgres:<pw>@postgres.railway.internal:5432/thothcraft`.
  Railway private networking has no TLS, so `DB_SSLMODE=disable` is set on
  the service — `server/pro_config.py`, `server/db.py`, and
  `server/init_db.py` all honor `DB_SSLMODE` (default `require` for external
  DSNs). No public proxy is exposed on the postgres service.
- **Edge**: `pgvector/pgvector:pg16` container in `deploy/edge/compose.yaml`,
  same codebase + `DATABASE_URL`.
- **Schema provisioning**: `initialize_database()` (called from the startup
  lifespan) runs `Base.metadata.create_all` scoped by `BRAIN_PROFILE` via
  `tables_for_profile()` in `server/db.py`, then the idempotent `ensure_*`
  functions for hand-written columns/tables. No Alembic; `run_migrations.py`
  pattern is the escape hatch for data migrations.
- **Supabase is retired**: the old `DATABASE_URL` pointed at the Supabase
  pooler. Cloud data starts fresh — users sign in again once; no migration
  was done by design.
- **Model minimization** (`server/db.py`, `CLOUD_TABLES`/`EDGE_TABLES`):
  profile `cloud` provisions only 16 tables —
  `user_account`, `session`, `automation_key`, `org_membership`,
  `invite_code`, `payment`, `usage_counter`, `usage_report`, `api_usage`,
  `audit_event`, `event_subscription`, `event_delivery`, `device`,
  `device_pairing`, `device_deployment`, `node_room`. Profile `edge` gets the
  other 29; `full` (current default) creates all 45. `BRAIN_PROFILE` becomes
  `cloud` on Railway only once the edge brain is live — until then the
  monolith still serves node-sync endpoints that touch edge tables.

## Key decisions

- One codebase, two profiles: avoids drift between cloud and edge APIs.
- Edge-initiated tunnel: no port forwarding, works behind CGNAT.
- LiteLLM as the single LLM gateway: local and hosted models behind one
  OpenAI-compatible API.
