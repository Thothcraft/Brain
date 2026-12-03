# Railway → cloud profile (D15.3) — inventory and plan

Status: **plan only.** No live profile flip or data migration this iteration;
the flip is a separately approved change (MA-12). Source: brain
`server/routes.py`, `server/v1/__init__.py`, `server/main.py` at the
coordination base. Live: `api.thothcraft.com/health` → `version 1.0.0`, no
`profile` field (monolith, effectively `full`). Deploy: `railway.toml` →
nixpacks, `python run.py`, healthcheck `/health`.

## Router inventory → target profile

| Mount | Router (file) | Target | Notes |
|---|---|---|---|
| `/`, `/health` | system_endpoints | cloud + edge | health schema adds `profile` (BR-F2) |
| `/token`, `/register`, `/profile` | auth_endpoints | cloud | legacy auth; D5/D14 |
| `/v1/auth/*` (OAuth broker, JWKS) | v1/auth_oauth | cloud | also Google connector consent (D17) |
| `/stripe/*`, `/v1/payments*`, `/v1/subscriptions*` | stripe_endpoints, v1/payments, v1/subscriptions | cloud | billing/entitlements |
| `/admin/*` | admin_endpoints | cloud | |
| `/v1/node/ws` | endpoints/node_ws | cloud (legacy channel, D1) | edge uses MQTT |
| `/device/*`, `/v1/devices*`, `/v1/deployments` | device_endpoints, v1/router | cloud = registry; edge = live state/actuation | split per TARGET source-of-truth |
| `/phone/*` | webhook_endpoints (Twilio) | cloud | needs public ingress |
| `/labs/*`, `/datasets/*` | labs_endpoints, dataset_endpoints | cloud (research) | not Omi; unchanged |
| `/query` | ai_endpoints | edge | LLM → LiteLLM |
| `/data/*`, `/sensors/*`, `/network/*`, `/spaces/*`, `/activity/*` | data, sensor, network, spatial, activity | edge | raw sensor + timeline |
| `/file/*`, `/folders/*`, resumable upload, `/validation/*` | file, folders, resumable_upload, validation | edge | D4 Supabase staged removal |
| `/v1/context*`, `/v1/chat*`, `/v1/automation*`, `/v1/faces*`, `/v1/privacy*` | v1/context*, chat, automation, faces, privacy | edge | `automation/keys` issuance may stay cloud |
| Omi compat `/v1/{conversations,action-items,users/*,integrations,task-integrations,captures,review,…}`, `/v2/{messages,files,sync-local-files,review,initial-message}`, `/v3/memories` | v1/app_compat (+root_router) | edge (OMI-F*) | current data in Railway `app_doc` → S5 migration |

## Data to migrate later (S5, D13 cutover)

- `app_doc` rows behind app_compat (conversations, memories, action items,
  people, integrations, review changes) → edge Postgres, per user, with
  parity check and rollback (D13). Single writer flips per domain.
- Supabase files referenced by `/file/*` → edge files service (D4).
- Sensor/activity history → edge, or archived in cloud read-only.

## Flip sequence (future, gated by MA-12)

1. Edge serves S2 natively and passes OMI-F6 on the MacBook.
2. Deploy cloud image with `BRAIN_PROFILE=full` + `profile` in `/health`
   (no behavior change); verify.
3. Per domain: freeze writes on cloud → migrate → edge becomes writer →
   cloud route returns relay/redirect; keep rollback snapshot.
4. Set `BRAIN_PROFILE=cloud` on Railway once every edge-target row is
   migrated or relayed.
