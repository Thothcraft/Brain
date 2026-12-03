# TARGET_ARCHITECTURE — iter-001

Authoritative target for this iteration. Sources: brain `docs/design.md` +
`ThothCraft_Architecture_Revised.md`, iot `docs/design.md` +
`mqtt-topics.md` + `ble-contract.md`, whispy `docs/design.md`, shared
operating contract §"Target product baseline". Where sources conflicted,
the DECISIONS entry governs.

## 1. Topology

```
apps ──HTTPS──► edge brain (LAN; mDNS _thoth-edge._tcp :8080)
apps ──HTTPS──► cloud brain ──WSS /edge/tunnel──► edge brain   (off-LAN)
nodes ──MQTT thoth/<node>/<subj>──► edge brain (mosquitto)
nodes ──WS /v1/node/ws──► cloud brain            (legacy channel, kept)
edge  ──register / JWKS fetch / heartbeat──► cloud
```

One codebase `thothcraft-brain`, `BRAIN_PROFILE=cloud|edge|full`
(default `full` preserves the monolith until the edge ships).

## 2. Source-of-truth matrix (mutation authority per domain)

| Domain | Authority (this iteration) | Store | Clients reach via | Notes |
|---|---|---|---|---|
| Identity/users | **Cloud brain** | Railway Postgres `user_account` | `/v1/auth/*` | Google-only; Firebase accept-path deprecated-kept (D5) |
| Billing/entitlements | **Cloud** | Railway Postgres | `/v1/payments`, `/v1/subscriptions` | Stripe unchanged |
| Device & node/edge registry | **Cloud** | `device`, `edge_nodes` | `/v1/devices`, `/v1/edge/register`, `/v1/edge/nodes` | node *runtime* data owned by its edge when migrated (D1) |
| Chat/conversations | **Edge** (target); today `app_doc` via app_compat | edge Postgres (target) / `app_doc` (current) | `/v1/conversations`, `/v2/messages` | staged migration D6 — no dual write |
| Structured memory | **Edge** (target); today `app_doc` | edge Postgres | new `/v1/memory/*` (additive), `/v3/memories` (current) | D6 |
| Tasks | Creator service owns task state (edge workers target layout; node `task.json` legacy) | task dirs on owning host | `/api/v1/tasks*` node; `/v1/tasks*` edge | D3; copies are read replicas |
| Timeline / activity lanes | **Edge** | edge Postgres context store | `/v1/context*`, `/api/activity` | ingest from MQTT + node channel |
| Notes | **Edge** | notes vault on edge FS | `/v1/notes*` (new) | markdown + backlinks; Syncthing-replicated |
| Files | **Edge** (target); Supabase today | edge FS/MinIO (target) | `/api/files*`, `/v2/sync-local-files` | D4 staged |
| Vault (.kdbx) | **Edge FS**, never decrypted server-side | edge FS | sync via files | BR-N4 |
| Models/datasets | **Edge** (serving); registry metadata cloud | edge Postgres + model dir | `/v1/models`, `/v1/deployments` | |
| Raw sensor data | **Edge** | edge Postgres/object store | `/v1/context*`, captures | nodes buffer + backfill (IOT-F2) |
| Live transcripts / audio (Omi `/v4/listen`, sync) | **Edge** | edge Postgres + edge FS (audio) | `/v4/listen`, `/v1/sync*` | D15/D17; audio never leaves edge |
| Screen activity / Rewind rows | **Edge** | edge Postgres (digital lane) + pgvector | `/v1/screen-activity*` | frames/OCR stay on client; only derived rows uploaded |
| Speaker profiles / people | **Edge** | edge Postgres | `/v3/speech-profile`, `/v1/users/people` | |
| Action items (Omi) | **Edge** | edge Postgres | `/v1/action-items` | distinct from task-runtime workspaces (D3) |
| Connectors (Calendar, Gmail) | consent = **Cloud** broker; data + tokens = **Edge** | edge Postgres (encrypted refresh tokens) | `/v1/calendar*`, `/v1/integrations*` | D17 |
| Audit/usage metering | **Cloud** | `audit_event`, `api_usage` | internal | |

Single-writer rule: exactly one authority column entry per domain is the
writer; everything else is a replica or RPC facade.

## 3. Auth model

- User JWT: RS256 `sub,email,role,plan,iat,exp` + `kid`; JWKS
  `GET /v1/auth/jwks.json`; dual-verify HS256 legacy (D2).
- Node token: HMAC over `{node_id,user_id,kind,iat}` from
  `/v1/edge/register` (kind=node); scope = MQTT login + node RPC only.
- Edge token: same scheme, `kind=edge`; scope = `/edge/tunnel` only.
- Edge offline validation: cached JWKS ≤ 24 h, refresh on unknown `kid`;
  rejected ⇒ 401. Expired token ⇒ 401; revoke = stop accepting `kid`.
- No fresh login while offline (documented limitation, not a defect).

## 4. Relay parity (D1)

| Path | Peer | Carrier | Authority |
|---|---|---|---|
| `WS /v1/node/ws` + `POST /v1/nodes/{id}/api` | room nodes | cloud | node channel contract §2 (existing tests pin it) |
| `WS /edge/tunnel` + `ANY /v1/relay/{path}` | edge brains | cloud | agent-plan contract table |
| node↔edge post-migration | nodes | MQTT + edge HTTP | node registered to edge via `/v1/edge/register` |

Rollback: both channels coexist; cutting a node from cloud-channel to
edge-channel is per-node config, reversible.

## 5. Edge service stack (`deploy/edge/compose.yaml` target)

brain-edge :8080 · postgres/pgvector :5432 · mosquitto :1883 ·
ollama :11434 · litellm :4000 · whisper :9000 · piper :5500 ·
ntfy :2586 · syncthing :8384/22000 · homeassistant :8123 · searxng :8888 ·
playwright (job container) · hub (optional) :3000 · restic (backup job).
Omi absorption additions (D15/D17): whisper service also runs Silero VAD
(+ optional diarization); Ollama serves an embeddings model; kokoro :8880
(optional TTS). No Firestore/Firebase/Omi-backend containers.

Node port exposure: only 8080 (+1883 MQTT, 22000 syncthing) on LAN; nothing
WAN-facing.

## 6. Task sandbox (target, D3)

`tasks/<UTC>_<id>/{manifest.json,input/,workspace/,output/,tests/,logs/,result.json}`

- Workers: containers or restricted processes; **no Docker socket**, no
  unrestricted host mounts, no uncontrolled host execution.
- Scoped file ops: approved local folders, device adapters, authorized
  Google Drive mount only.
- Idempotency: stable `task_id`; non-idempotent interrupted effects →
  `unknown` until reconciled (never blind-replayed).
- Status vocabulary (frozen): `queued → preparing → running →
  awaiting_approval → completed | failed | cancelled | unknown`
  (`+ blocked`, `retrying` allowed transient states).

## 7. Activity graph (contract-pinned)

Time-x × categorical lanes {physical, verbal, audio, digital} + location
lane/overlay {GPS+accuracy, place, building, room, zone, in/out/unknown}.
Each point stores recorded-ts + ingest-ts, interval, source, confidence,
provenance, optional subject attribution, artifact ref, privacy policy.
Overlap/late-arrival/dedup/offline-buffer/clock-uncertainty are first
class. Observation ≠ inference ≠ user-correction ≠ unknown; room
occupancy is not individual identification.

## 8. Notification pipeline

ntfy on edge → phone/Room1 gateway → watch (BLE, InfiniTime notification
char). Unified envelope: `{target, category, priority, expiry, quiet_hours,
privacy-filtered body, dedup_key, retries}` + observed delivery state.
"Gateway accepted" ≠ "displayed" — delivery states: `queued | sent |
gateway_ack | displayed | expired | failed`. Watch actions limited to safe
scopes; sensitive approvals require a trusted client.

## 9. Trust boundaries / permissions

- Monitoring/audio/digital-activity/file-access/remote-control: consented,
  scoped, revocable, audited.
- Kismet/radio: metadata only; unverified radios ≠ registered appliances.
- No server-side vault decryption; no plaintext secrets; env-only config.
- Model-cloud fallback only by explicit policy/consent flag.

## 10. Quantitative targets (provisional pending measurement)

| Metric | Target | Source |
|---|---|---|
| node event → edge ingest | ≤ 2 s | IOT-F1 |
| chat first token p95 | < 2 s (local 7–14B) | BR-N5 — measure on 8945HS first |
| STT realtime factor | < 0.5 CPU | BR-N5 |
| relay timeout | 30 s | agent-plan contract |
| edge tunnel ping | 20 s | agent-plan contract |
| golden image | ≤ 2 GiB compressed | IOT-N2 |
| sense-node footprint | < 1.5 GB RAM | IOT-N1 |

## 11. UI contract summary (detail in PRODUCT_SPEC.md)

One navigation model: **Home / Activity / Tasks / Devices / Notes /
Settings** on every client; **Hub** = power surface (remote desktop/files/
terminal/diagnostics); local dashboard = edge service health; research
dashboard = raw/derived sensor workbench. Native differences allowed in
chrome, not in state semantics. All screens share the state contract:
`loading | empty | offline | error | permission-denied` + location
precision + notification permission states.

## 12. Omi feature absorption (D15–D19)

- `brain-edge` is the only API the Omi-derived clients talk to; the route
  families and tiers live in `contracts/omi-compat/route-matrix.yaml`.
  Capability gating per D16.
- Ported logic lives in brain (e.g. `server/omi_port/` for prompts,
  conversation processing, memory extraction, retrieval tools) behind
  repository interfaces over edge Postgres/pgvector/FS; providers via
  LiteLLM/whisper/Piper.
- Cloud profile (Railway) after minimization: auth/OAuth broker (incl.
  Google connector consent), billing, registry, relay (tunnel v2), audit.
- Slices: S1 milestone (MS-*) → S2 Omi core offline on macOS (OMI-F1..F6,
  F11) → S3 desktop parity (OMI-F7) → S4 realtime voice, connectors, MCP
  (OMI-F8..F10) → S5 D13 cutover of Railway `app_doc` data into edge.
