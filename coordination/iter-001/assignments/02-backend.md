# Assignment — Agent 2 (Backend: brain + iot + whispy)

**Owns:** `thothcraft-brain` (except `coordination/`), `thothcraft-iot`,
`whispy` working trees; `handoffs/02-backend.md`.
**Branches:** `agent/brain-edge-profile`, `agent/iot-sense-node`,
`agent/whispy-mqtt-contract` → PRs to `main` (merge commits).
**Implement against:** pinned acceptance SHA + `contracts/` only;
frozen requirements may not be edited by you.

## Brain (requirements BR-F2/F3/F4/F6/F15, BR-N7; MS-1/3/4)

Follow `docs/agent-plan.md` tasks 1–8 — with these deltas:

- Tunnel/registry/relay **add** to the existing node channel; do not
  remove `/v1/node/ws`, `/v1/nodes/{id}/api` (D1).
- Task workspace uses `contracts/schemas/task-manifest.schema.json`
  layout + status vocabulary (D3); node `task.json` API stays via adapter.
- `app_compat` routers: classify under profile gating so released clients
  keep working on `full`/`edge` (D13).
- Supabase storage untouched (D4); file service migration is later.
- JWT dual-verify HS256+RS256 (D2).
- `deploy/edge/compose.yaml` stack per TARGET_ARCHITECTURE §5.

## IoT (IOT-F1/F2/F11; MS-1)

Follow `thothcraft-iot/docs/agent-plan.md` tasks 1–8 — edge_bus,
edge_client, wire emitters, cmd handler, `thoth pair` extension,
sense profile. Preserve local recording/dashboard/history and the
voice/capture path (buds → `/api/v1/voice/turn`).

## Whispy (WSP-F1a)

`contracts/schemas/mqtt-envelope.schema.json` = byte-identical copy of the
frozen coordination schema + per-subject fixtures; bump core version;
nothing else.

## Definition of done

Pinned acceptance green; existing suites no worse than Agent 1's recorded
baseline (K1/K2 may remain if documented, not masked); compose file
`config`-validates; integration checks in the agent-plan run or are
explicitly marked env-blocked in the handoff.

## Omi absorption (OMI-F1..F5, F7..F11, N1; D15–D19)

Branch `agent/brain-omi-compat` (after S1 lands on `agent/brain-edge-profile`).
Order: capabilities → identity → `/v4/listen` → conversations → memories →
chat → action items → tunnel v2 → S3 → S4. `apps/backend` is read-only
reference: port with MIT notice + source SHA; never import, vendor or
deploy it. No `firebase_admin` under `BRAIN_PROFILE=edge`.
