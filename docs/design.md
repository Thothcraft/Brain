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
| users, subscriptions, devices registry, edge registry | cloud Postgres |
| context evidence, timeline, chats, memories (pgvector), files index, automations | edge Postgres |
| notes vault, password `.kdbx`, drives | filesystem on edge, Syncthing-replicated |

## Key decisions

- One codebase, two profiles: avoids drift between cloud and edge APIs.
- Edge-initiated tunnel: no port forwarding, works behind CGNAT.
- LiteLLM as the single LLM gateway: local and hosted models behind one
  OpenAI-compatible API.
