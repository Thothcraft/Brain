# DECISIONS — iter-001

Status: `accepted` = Agent 0 decision within coordinator authority ·
`proposed` = needs human approval before implementation · `blocked` =
cannot proceed.

## D1 — Two relay mechanisms: node channel vs edge tunnel — `accepted`

**Conflict.** Two tunnel designs exist:

- *Current*: `WS /v1/node/ws` + `POST /v1/nodes/{id}/api` + `/v1/events`
  (`server/endpoints/node_ws.py`) — node-initiated WS, portal/mobile relay,
  room docs, observation batches.
- *Target* (agent-plan + contract): `WS /edge/tunnel` +
  `ANY /v1/relay/{path}` — edge-brain-initiated WSS carrying app→edge HTTP.

**Decision.** They are different tunnels for different peers and **both
stay**:

- `/v1/node/ws` remains the **node** channel (room nodes, metadata, room
  cache, observation ingest). Apps keep calling `/v1/nodes/{id}/api`.
- `/edge/tunnel` is for **edge brains** only (`kind=edge`); `/v1/relay/*`
  forwards *user* requests to the edge. New code, additive.
- No dual-write authority: node-channel mutations (room doc, observations)
  stay node-channel; edge-relay traffic is plain HTTP proxying to the edge
  app which owns its own stores. When a node is managed by an edge, the
  edge — not the cloud — is its data authority; the cloud node channel may
  still carry provisioning/relay for un-migrated nodes during the
  transition (parity documented in TARGET_ARCHITECTURE §4).

## D2 — JWT: dual-verify HS256 + RS256 — `accepted`

`server/auth.py` signs HS256 today. Migration per contract: issue **RS256**
with `kid`, publish JWKS at `/v1/auth/jwks.json`, **accept both** until all
outstanding HS256 tokens expire (token TTL bounds the window — verify TTL
in code; if refresh-token flow exists the dual-verify window extends to
refresh expiry). Edge caches JWKS ≤ 24 h, refreshes on unknown `kid`.
Fresh login offline is **not** claimed; cached-credential expiry/revocation
semantics are specified in `contracts/` (auth lifecycle).

## D3 — Task workspace layout — `accepted`

**Conflict.** Room node `thoth/tasks.py` uses
`<task_id>/{task.json,inputs/,code/,outputs/,runs/}` with routes
`codex|local`. Target spec requires
`tasks/<UTC_timestamp>_<id>/{manifest.json,input/,workspace/,output/,tests/,logs/,result.json}`.

**Decision.** The **edge brain** task worker adopts the target layout
verbatim (versioned `manifest.json`, `result.json` with artifact
checksums). The node task API is a **legacy adapter**: `task.json`
continues to be served to shipped clients; a mapping layer translates
fields (`task.json` → manifest v1). One mutation authority: whichever
service created the task owns its state transitions; cross-service copies
are read-only replicas. Task status vocabulary frozen in
`contracts/schemas/task-manifest.schema.json` (§status enum).

## D4 — Supabase storage: staged removal — `accepted`

`SUPABASE_*` writes stay live until the edge files service (or MinIO in the
edge compose stack) is verified end-to-end on real uploads. Order: edge
files service → dual-read cutover → env-var removal in a later iteration.
Removing the env vars early is a defect.

## D5 — Auth providers: Google-only + legacy Firebase — `accepted`

Google-only OAuth broker is the sign-in authority (`/v1/auth/*`). The
Firebase ID-token acceptance path in `server/auth.py` exists for shipped
omi-based apps: **keep accepting** Firebase tokens (marked deprecated) until
app-side migration is verified; removing it breaks released clients.
No new Firebase-dependent surface.

## D6 — Memory/chat authority during migration — `accepted`

`app_doc` JSON store via `app_compat` remains the current authority for
conversations/memories/folders/people. Target structured-memory API (typed
add/update/remove/no-op, revision fencing, rollback, single authority) is
**additive**: new `/v1/memory/*` endpoints land first, clients opt in, then
`app_doc` is migrated once (staged migration with rollback; never two live
writers). Chat transcript authority stays with the existing app-compat
paths until the same staged migration.

## D7 — Wire contracts preserved — `accepted`

MQTT envelope `{"v":1,"ts","node_id","subject","data"}` and all BLE UUIDs in
`iot/docs/ble-contract.md` are **unchanged** this iteration. Breaking
changes must add `.v2` subjects / new characteristics, never mutate.

## D8 — Team root & coordination repo — `accepted`

Team root = `/home/gad/Desktop/thothcraft` (clones already live here).
Coordination: `thothcraft-brain@team/iter-001/coordination`,
`coordination/iter-001/`. MacBook/other machines fetch this ref from
GitHub once pushed (MA-4). `website` is excluded from the four dev repos;
its updates happen post-verification.

## D9 — Edge stack: reuse documented compose set — `accepted`

Reuse the documented stack (Postgres/pgvector, Mosquitto, Ollama, LiteLLM,
faster-whisper, Piper, ntfy, Syncthing, Home Assistant, SearXNG, restic,
Playwright) — no evidence yet justifying different services. Model choices
for local LLM are **provisional** (7–14B class) pending real benchmarks on
the 8945HS/780M (NFR BR-N5 is provisional until measured; record bench in
verification).

## D10 — Discovery/trust boundaries — `accepted`

- LAN: apps/nodes discover edge via mDNS `_thoth-edge._tcp` /
  `thoth-edge.local`; env overrides `EDGE_MQTT_HOST`, `EDGE_HTTP_URL`.
- Off-LAN: only via cloud `/v1/relay/` over the edge-initiated tunnel;
  no inbound ports on the box, no exposed inference ports.
- Scopes: user JWT (all /v1 user routes), node token (MQTT auth + node RPC
  scope only — node tokens cannot call user APIs), edge token (tunnel only).
- Offline: full local operation on LAN with cached JWKS; cloud-only lanes
  degrade explicitly.

## D11 — Box is also the dev host — `proposed`

`gad-c` is both the coordination/dev machine and the intended Edge Box.
Risk: dev work contends with live edge workloads later. Mitigation: edge
services run containerized with resource limits; task workers are isolated
per the task sandbox spec. Confirm with human that `gad-c` is the
production edge target.

## D12 — Release workflow ownership — `accepted`

Root `.github/workflows/release.yml` for iot (per IoT agent-plan task 8)
belongs to Agent 2 scope (backend/iot) but is **de-prioritized** behind the
milestone slice; image publishing stays manual this iteration.

## D13 — Two control planes: edge brain vs omi-kernel backend — `accepted` (human directive 2026-12-03: "use the edge brain for transcription, chat, etc.")

**Conflict.** Two backends claim overlapping domains:

- `thothcraft-apps/backend/` (omi-derived): canonical memory + task
  intelligence guarded by locked invariants INV-MEM-1..5; desktop kernel
  `omi-agentd.sqlite3` owns the chat transcript (INV-CHAT-1); Firebase
  Auth + Firestore data plane (INV-AUTH-1, INV-DATA-1).
- `thothcraft-brain`: the cloud/edge target (contract baseline: edge owns
  chat/memory/tasks/files/timeline; `app_compat.py` already re-hosts the
  app-facing doc surface).

**Decision.** This iteration is **additive, not a cutover**:

1. The omi kernel keeps its authority where invariants bind it:
   desktop chat transcript = kernel journal; memory/task canonical
   authority = apps `backend/` until a tested migration exists. No
   dual-write.
2. `thothcraft-brain` edge ships the *new* surface the milestone needs
   (device/edge registry, MQTT ingest, task workers, relay) — these are
   domains the omi backend doesn't own, so no conflict.
3. For chat/memory domains there is exactly one writer per store per
   account: shipped clients keep their current plane (brain `app_compat`
   or omi backend as they do today). A migration to the edge authority is
   a **later iteration**, designed as a staged one-way cutover with
   parity proof + rollback (INV-MEM-3/4/5, INV-CHAT-1 constrain it —
   backend rows may only become canonical via the kernel's import path).
4. `app_compat` stays wired under profile `full`/`edge`; under `cloud` it
   is a cloud concern only where the monolith already serves it
   (preserve released-client behavior; profile-gating tests pin which
   routers mount where — BR-N7).
5. New UI (PRODUCT_SPEC) reads through brain endpoints only; no new code
   path may mint writes into `backend/` stores or the kernel journal.

**Direction (confirmed):** full absorption — the edge brain is the target
authority for transcription (STT), chat, memory, tasks and the rest of the
contract baseline. Coexistence is transitional only, bounded by the staged
migration (steps 1–5 above). The next iteration must design the one-way
cutover of memory/chat authority into brain with parity proof + rollback,
honoring INV-MEM-3/4/5 and INV-CHAT-1 (kernel import path is the only way
backend rows become canonical).

## D14 — Firebase: two uses, one deprecation path — `accepted`

Apps currently use Firebase Auth (project `thothcraft`) + Firestore
sync paths; brain's broker is Google OAuth issuing brain JWTs. Both stay:
released clients need Firebase acceptance (D5); the thoth profile keeps
its Firebase project. Direction: clients migrate token-at-edge → brain
JWT (RS256/JWKS); Firestore-as-data-plane is *not* part of the edge
target — edge Postgres is. No new Firestore dependencies may be added;
existing ones are untouched until cutover.

## Open items (BLOCKED until noted)

- B1: ~~apps inspection pending~~ — **cleared**; apps clone completed,
  findings in SYSTEM_STATE §9.
- B2: GitHub push of this coordination branch needs user credentials
  (MA-4). Until pushed, GitHub-as-authoritative-source is not satisfied;
  local checkout is the mirror.
