# omi-compat — contract for serving Omi-derived clients from the Edge Brain (D15–D19)

| File | Binds |
|---|---|
| `route-matrix.yaml` | every route family the Flutter, Electron and macOS clients call, with tier (`S2`/`S3`/`S4`/`cloud`/`not_supported`) and call-site counts. **Generated**: `python3 gen_route_matrix.py <thothcraft-apps>`; change tiers in `TIERS`, never the counts by hand |
| `capabilities.schema.json` | `GET /v1/edge/capabilities`; clients hide features whose family is `not_supported` or `degraded` |
| `../schemas/tunnel-frame.v2.schema.json` | streams over the edge tunnel (SSE + WebSocket) so `/v4/listen`, `/v2/realtime` and streaming chat work off-LAN |

Wire shapes: for each family the edge must return what the client decoders in
`thothcraft-apps` expect. The reference is `thothcraft-apps/backend` at the
pinned apps SHA (routers + `models/`) and `thothcraft-apps/contracts/client-compat/`.
Shape parity, not LLM text parity, is what acceptance checks.

`/v4/listen` frame protocol: copy of `apps/backend/routers/transcribe.py`
(query params, binary audio frames, JSON segment/event messages, close codes
1000 = finalize, 1001 = keep in progress). Agent 1 records the exact frames
from the reference backend in offline mode as fixtures under `acceptance/`.

Tier semantics:

- `S2` — Omi core offline: sign-in, profile, live transcript, conversations,
  memories, chat, action items, offline audio sync. Required for macOS first.
- `S3` — desktop parity: screen activity/Rewind ingest, files/imports, TTS,
  speech profiles, goals/proactive/intelligence surfaces, search, agent tools, devices.
- `S4` — realtime voice (`/v2/realtime`, `/v1/proxy`), connectors
  (Google Calendar, Gmail, task integrations, phone, messaging, X) and MCP.
- `cloud` — served only by the cloud-brain profile (billing, identity).
- `not_supported` — edge answers `501 {"detail": ..., "code": "not_supported"}`
  and advertises `state: not_supported` in capabilities (Omi marketplace,
  personas, developer keys, Omi ops surfaces).
