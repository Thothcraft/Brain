# Agent plan — thothcraft-brain (cloud + edge profiles)

You are one of three agents working **in parallel** on the thothcraft
architecture migration. You own **only** `Thothcraft/thothcraft-brain`.
The IoT agent owns `thothcraft-iot` (+ `whispy` SDK changes), the Apps agent
owns `thothcraft-apps`. A fourth agent updates the website after all three
finish. Do not edit other repos; integrate through the contracts below.

Read first: `docs/requirements.md`, `docs/design.md`, `deploy/README.md`,
and the system docs at https://docs.thothcraft.com/#/project/design.

## Context (current state)

- FastAPI app, entry `server/main.py`; SQLAlchemy models in `server/db.py`
  (SQLite in dev, Postgres DSN in prod). Deployed on Railway as
  `api.thothcraft.com` (also `web-production-d7d37.up.railway.app`).
- Sign-in is **Google-only**: `server/v1/auth_oauth.py` (broker:
  `/v1/auth/authorize`, `/v1/auth/callback`, alias
  `/v1/integrations/google/callback`, `/v1/auth/token`, web `/v1/auth/google`).
  Password routes in `server/endpoints/auth_endpoints.py` return 410.
  Tokens: `server/auth.py::create_access_token` (check algorithm — HS256 today).
- Railway env already set: `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`,
  `GOOGLE_OAUTH_REDIRECT_URI`, `GOOGLE_WEB_REDIRECT_URIS`, `SECRET_KEY`, DB URL.
- **DB is Railway Postgres now** (service `postgres` in the `thothcraft`
  project, `postgres.railway.internal`, db `thothcraft`); Supabase is retired
  with no data migration. `DB_SSLMODE` env controls sslmode (Railway sets
  `disable` for private networking; default `require`). Schema bootstrap:
  `initialize_database()` runs `Base.metadata.create_all` scoped to
  `BRAIN_PROFILE` via `tables_for_profile()` — the cloud/edge table split is
  already classified in `server/db.py` (`CLOUD_TABLES` 16 / `EDGE_TABLES` 29,
  profile `full` = all). See `docs/design.md` §Database.
- **Supabase storage still live**: `server/storage.py` +
  `server/utils/supabase_storage.py` write file uploads to Supabase Storage
  and `SUPABASE_*` env vars are still set on Railway. File storage is
  data-gravity — move it to the edge files service (or S3-compatible
  MinIO in the edge compose stack) under the `edge` profile, then the vars
  can be dropped. Do NOT delete the env vars before that lands.
- Tests: `python -m pytest tests -q`. One known pre-existing failure:
  `tests/test_context_builder.py::test_bundle_capabilities_reflect_live_sensors`
  (not yours to fix unless trivial; never mask it).
- `deploy/cloud/` and `deploy/edge/` are empty placeholders.

## Goal

One codebase, two profiles selected by `BRAIN_PROFILE=cloud|edge|full`
(default `full` = every route + all tables, preserving today's monolith until
the edge ships). Ship the integration surface the other agents build against:
JWKS, edge/node registry, relay tunnel, and the edge Docker Compose stack.

## Shared integration contract (binding — the other agents code against this)

| Item | Contract |
|---|---|
| JWT | RS256, header `kid`; claims `sub` (user id str), `email`, `role`, `plan`, `iat`, `exp`. Keep accepting existing HS256 tokens until they expire (dual verify). |
| JWKS | `GET /v1/auth/jwks.json` → `{"keys":[{kty,n,e,kid,alg:"RS256",use:"sig"}]}`; key from env `JWT_PRIVATE_KEY_PEM` (generate dev key if unset, log a warning) |
| Edge register | `POST /v1/edge/register` (Bearer user JWT) body `{"kind":"edge"|"node","name":str,"hostname":str}` → `{"node_id":str,"token":str,"mqtt":{"username":node_id,"password":token}}`. Token = HMAC(`SECRET_KEY`) over `{node_id,user_id,kind,iat}`; verify with `verify_node_token()` |
| Node list | `GET /v1/edge/nodes` (Bearer user JWT) → `[{node_id,kind,name,hostname,last_seen,online}]` |
| Tunnel | `WS /edge/tunnel?token=<edge token>` (kind must be `edge`). Frames JSON: request `{"id","method","path","headers","body_b64"}` → response `{"id","status","headers","body_b64"}`; ping `{"type":"ping"}` every 20 s |
| Relay | `ANY /v1/relay/{path:path}` (Bearer user JWT) → forwarded over that user's live edge tunnel; 503 `{"detail":"edge offline"}` when none; 504 after 30 s |
| Health | `GET /health` → `{"ok":true,"profile":"cloud"|"edge","version":str}` (apps use this for edge discovery) |
| mDNS (edge) | advertise `_thoth-edge._tcp` port 8080, hostname `thoth-edge.local` (zeroconf) when `BRAIN_PROFILE=edge` and `EDGE_MDNS=1` |
| MQTT ingest (edge) | subscribe `thoth/+/+` on `MQTT_URL`; envelope per `thothcraft-iot/docs/mqtt-topics.md` (`{"v","ts","node_id","subject","data"}`); persist to the context evidence store |

## Tasks

1. **Profile gating** — `server/profile.py`: `PROFILE = os.getenv("BRAIN_PROFILE","full")`,
   helpers `is_cloud()`, `is_edge()`. In `server/main.py`, classify every
   router: cloud = auth/oauth, accounts/profile, billing (payments,
   subscriptions, plans), privacy, edge registry, relay, health; edge = all
   (including the cloud set, so a single edge box can run standalone).
   Cloud must **not** mount media/inference/files/context routers.
   Table provisioning is already scoped: `tables_for_profile()` in
   `server/db.py` — `cloud` creates only the 16 `CLOUD_TABLES`. Any NEW
   cloud-scoped table you add (e.g. `edge_nodes` in task 3) must also be
   added to `CLOUD_TABLES` or it won't exist in the cloud DB.
2. **RS256 + JWKS** — `server/v1/jwks.py`; update `create_access_token` to
   RS256 with `kid`; verification accepts RS256 (JWKS) and legacy HS256.
3. **Edge registry** — `server/v1/edge_registry.py` + table `edge_nodes`
   (`node_id`, `user_id`, `kind`, `name`, `hostname`, `created_at`,
   `last_seen`). Migration via existing `server/run_migrations.py` pattern.
4. **Tunnel + relay** — `server/v1/edge_tunnel.py` (in-process registry
   `user_id → websocket`; one edge per user, newest wins) and
   `server/v1/relay.py`. Edge-side client: `server/edge/tunnel_client.py`
   (dials `EDGE_CLOUD_URL` + `/edge/tunnel`, executes frames against the
   local ASGI app via `httpx.ASGITransport`, reconnect with backoff).
5. **Edge MQTT ingest** — `server/edge/mqtt_ingest.py` (paho-mqtt or
   aiomqtt), started on app startup when `is_edge()` and `MQTT_URL` set.
6. **Edge stack** — `deploy/edge/compose.yaml` with services: `brain`
   (this repo, `BRAIN_PROFILE=edge`), `postgres` (`pgvector/pgvector:pg16`),
   `mosquitto` (`eclipse-mosquitto:2`, password file from registry tokens),
   `ollama`, `litellm` (config routing `local/*` → ollama, `anthropic/*` →
   Anthropic with `ANTHROPIC_API_KEY`), `whisper` (faster-whisper server),
   `piper`, `ntfy`, `syncthing`, `searxng`. `deploy/edge/.env.example`,
   `deploy/edge/litellm.yaml`, `deploy/edge/mosquitto.conf`,
   `deploy/edge/README.md` (bring-up steps on a fresh Debian 12 mini PC).
7. **Cloud deploy** — `deploy/cloud/README.md` + `railway.json` (or
   nixpacks) setting `BRAIN_PROFILE=cloud`; document the Railway Postgres
   wiring (`DATABASE_URL` → `postgres.railway.internal`, `DB_SSLMODE=disable`).
   Do not change the live Railway service yourself; list the env diff
   (`BRAIN_PROFILE=cloud` flip + any removed Supabase leftovers) in the PR
   so the operator applies it only after the edge brain is verified live.
8. **Docs** — update `docs/design.md`/`docs/requirements.md` if you diverge;
   add `docs/api-edge.md` documenting the contract table above.

## Tests (must pass; add to `tests/`)

- `test_profile.py` — with `BRAIN_PROFILE=cloud` a context/files route is 404
  and `/v1/auth/authorize` responds; with `edge` both respond. Build the app
  via a factory (`create_app()`), don't rely on import-time globals.
- `test_jwks.py` — JWKS shape; a freshly issued token verifies against JWKS
  using `python-jose`/`PyJWT`; legacy HS256 token still accepted.
- `test_edge_registry.py` — register → node token verifies; 401 without
  bearer; list returns the node.
- `test_edge_tunnel.py` — Starlette `TestClient` websocket as fake edge;
  `/v1/relay/health` round-trips; 503 with no edge.
- `test_mqtt_ingest.py` — feed a sample envelope to the handler function
  (no broker); evidence row persisted; malformed envelope rejected.
- Existing suites (`test_auth_oauth.py`, `test_auth_registration.py`,
  `test_app_compat.py`, ...) stay green.

## Integration checks (run at the end, document results in the PR)

1. `docker compose -f deploy/edge/compose.yaml config` validates.
2. Local: run cloud (`BRAIN_PROFILE=cloud`, port 8001) and edge
   (`BRAIN_PROFILE=edge EDGE_CLOUD_URL=http://localhost:8001`, port 8080);
   register the edge, start tunnel client, `curl localhost:8001/v1/relay/health`
   with a user JWT returns the edge's health.
3. `curl /v1/auth/jwks.json` on the cloud instance; verify a token from the
   edge instance offline.

## Rules

- Work on a branch `agent/brain-edge-profile`; open a PR to `main` with a
  merge commit (no squash). Don't push to `main` directly.
- Don't touch Railway/Vercel settings; list required env changes in the PR.
- Never commit secrets; `.env.example` only.
- Keep every currently-used endpoint working (apps in the field call them).
