# SYSTEM_STATE — iter-001 baseline (Agent 0)

Recorded 2026-12-03 on the Edge Box (`gad-c`). Evidence class per item:
`[live]` verified at record time · `[repo]` verified from the git tree ·
`[doc]` claimed by docs, not re-verified · `[stale]` recorded earlier, may
have drifted.

## 1. Team workspace

| Item | Value |
|---|---|
| Team root | `/home/gad/Desktop/thothcraft` (existing root selected by Agent 0; supersedes proposed `~/thothcraft-team/`) |
| Coordination repo | `Thothcraft/thothcraft-brain`, branch `team/iter-001/coordination`, dir `coordination/iter-001/` |
| Iteration ID | `iter-001` |
| GitHub push | **NOT DONE** — no git credentials/`gh`/SSH on this box; branch exists locally only. See MANUAL_ACTIONS MA-4. |

## 2. Repository baselines `[repo]`

| Repo | Branch | Base SHA | Worktree | Notes |
|---|---|---|---|---|
| thothcraft-brain | main | `519d5a913af81c9162a3d4c118ff12797e588c75` | clean | coordination branch forked here |
| thothcraft-iot | main | `cdc07b42b62fd297e1e9e71f2bf291ada978b6ad` | clean | monorepo, 4947 files |
| whispy | main | `bd9802b97881c7a5060be7506dc9c0411df22c4e` | clean | SDK + contracts |
| thothcraft-apps | main | `b08597ddf0c5…` (expected; verify after clone) | cloning | clone in progress during baseline; verify SHA before Agent 1 starts |
| website | main | `0a926f58a23e7fab53404d2ccc96798943c2cd6f` | clean | not one of the four dev repos; docs/release surface only |

Observed remote branches of interest: brain `agent/device-capture-presence`,
`codex/dataset-label-counts`; iot `archive/watch-main`. Neither is a base.

## 3. Edge Box inventory `[live]` — host `gad-c` (10.0.0.59/24 Wi-Fi)

| Item | Value |
|---|---|
| OS | Ubuntu 26.04 LTS (Resolute Raccoon), kernel 7.0.0-14-generic, x86_64 |
| CPU | AMD Ryzen 9 8945HS, 8 cores / 16 threads |
| GPU | Radeon 780M (HawkPoint1 iGPU, `/dev/dri/renderD128`); **no NVIDIA** |
| RAM | 41 GiB total, ~37 GiB available |
| Disk | 915 GB NVMe, 20 GB used, 849 GB free |
| Net | Wi-Fi `wlp4s0` 10.0.0.59/24, gw 10.0.0.1; no wired link up |
| Bluetooth | MediaTek controller `D0:12:55:B8:EB:34`, powered on |
| Docker | **absent** (no `docker`, systemd unit inactive) — blocks edge compose + mosquitto test |
| Toolchain | python 3.14.4 only — **no pip, no venv, no node/npm, no curl** (wget/apt/git present) |
| Listening services | none product-related (CUPS, devin-desktop, language_server only) |

Install prerequisites are manual actions (sudo required) — see MANUAL_ACTIONS.

## 4. Cloud / external state `[live]`

| Endpoint | Result |
|---|---|
| `https://api.thothcraft.com/health` | 200 `{"status":"healthy","version":"1.0.0"}` — **no `profile` field**; profile gating not deployed |
| `https://hub.thothcraft.com` | 200 |
| `https://docs.thothcraft.com` | 200 (docsify from `whispy/docs`) |
| `https://thothcraft.com` | 200 |

Latency ~8–10 s first hit (Railway cold start observed; treat as unverified
perf signal, not an SLO measurement).

## 5. Fleet / device reachability `[live]`

| Device | Status |
|---|---|
| This box (`gad-c`) | **live** — intended Edge Box |
| Router 10.0.0.1 | live |
| RPi5 Room1 + radar | **unreachable** — not on LAN, not advertising `thoth*` over BLE |
| ESP32 CSI | unverified — no `thoth-csi-*` BLE/serial observed |
| Watch (PineTime) | unverified — no `thothWatch` BLE |
| Omi necklace | unverified — no `thoth`/`thothNecklace` BLE |
| PineBuds earbuds | unverified — no `thothBuds` BLE |
| MacBook / iPhone / Android | unverified — absent from LAN scan; Mac inventory needs user (MA-6) |
| HA appliances | unverified — BLE neighborhood shows only unidentified LED/Govee-class radios (`ELK-BLEDOM`, `GBK_H613E`, …); per contract these are **unverified radio observations, not registered appliances** |
| Registered nodes `thoth-chen`, `thoth-april`, `thoth-laptop` | `[stale]` all offline per committed `fleet_probe_out.txt` (HTTP 503 "no ws tunnel"); not re-verified (no creds) |

## 6. thothcraft-brain code state `[repo]` — @519d5a91

- Prior agent-plan (`docs/agent-plan.md`) **not yet implemented on main**:
  no `server/profile.py`, `v1/jwks.py`, `v1/edge_registry.py`,
  `v1/edge_tunnel.py`, `v1/relay.py`, `server/edge/`; `deploy/cloud/` and
  `deploy/edge/` still `.gitkeep`-only (confirms planning snapshot).
- Auth: `server/auth.py` `ALGORITHM` default **HS256**; RS256 migration
  pending. Firebase ID-token acceptance path exists (`auth.py` ~L402) for
  omi-based apps — do **not** remove.
- OAuth: Google-only broker in `server/v1/auth_oauth.py`; password routes →
  410 (doc claim, spot-verified in `auth_endpoints.py` presence only).
- Existing node channel `server/endpoints/node_ws.py`: `WS /v1/node/ws` +
  `POST /v1/nodes/{id}/api` relay + `/v1/events` — the *current* tunnel
  mechanism to preserve (contract §2 frames).
- `server/v1/app_compat.py`: locked omi-kernel app surface — `/v1`
  conversations/memories/action-items/folders/people/activity + root
  `/v2/*`, `/v3/memories` — JSON docs in `app_doc`. This is the current
  mutation authority for those domains.
- `server/db.py`: `CLOUD_TABLES` (16) / `EDGE_TABLES` (29) split already
  implemented; `initialize_database()` provisions per `BRAIN_PROFILE`.
- Supabase storage still live (`server/utils/supabase_storage.py`,
  `SUPABASE_*` env on Railway) — documented migration target: edge files
  service/MinIO; env vars must not be dropped early.
- Tests: `tests/` 28 files, CI `pytest` on py3.11/3.12.
- Recorded run `[stale]` `pytest_out.txt`: **1 failed / 103 passed** —
  `test_node_channel.py::test_ws_event_frames_and_room_cache`.
  Agent-plan `[doc]` names `test_context_builder.py::
  test_bundle_capabilities_reflect_live_sensors` as known-failing.
  → Re-run required once pip exists; treat both as candidate baseline
  failures until re-verified (see acceptance/baseline).

## 7. thothcraft-iot code state `[repo]` — @cdc07b42

- `firmware/room-node` package `thoth`: daemon, `local_api` (dashboard +
  server), `tasks.py` (`task.json` + `inputs/code/outputs/runs`, `codex`/
  `local` routes), `voice.py` (buds double-tap → `VoiceSession` →
  `/api/v1/voice/turn`), provisioning, bluetooth, observations — the
  *existing* node task/voice/capture paths to preserve.
- `edge_bus.py` / `edge_client.py` **absent** — MQTT publisher unimplemented
  (IoT agent-plan task 1/2 not landed).
- `docs/mqtt-topics.md` + `docs/ble-contract.md` are binding wire contracts;
  envelope `{"v","ts","node_id","subject","data"}`, subjects `*.v1`.
- `firmware/*` for watch/earbuds/necklace are imported forks (subtree-merge
  upstream policy in AGENTS.md); necklace is record-only.
- Room-node tests exist (`tests/` 25 files); not run — no pip on box.

## 8. whispy state `[repo]` — @bd9802b9

- Core `packages/whispy`: Device/Sensor/SampleStream/WindowSynchronizer/
  Processor/Actuator/Client; `cloud/client.py` reaches brain.
- 15 packages (`whispy-sensor-*` ×8, `whispy-model-*` ×4,
  `whispy-actuator-*` ×3) + `contracts/` 15 schemas + 15 fixtures.
- `contracts/schemas/mqtt-envelope.schema.json` **absent** — pending
  (assigned to Agent 2 in this iteration).

## 9. thothcraft-apps state `[repo]` — @b08597dd (clone completed during baseline)

Omi-fork monorepo (upstream `BasedHardware/omi`, mirror branch
`upstream-main`). Layout: `app/` Flutter (flavors dev/prod + `thoth`
env profile → `https://api.thothcraft.com/`, Firebase project
`thothcraft`), `desktop/macos` Swift (kernel journal
`omi-agentd.sqlite3`), `desktop/windows` Electron (pnpm 10/Node 22),
`web/hub` Next.js 15 (thothHUB, Railway Dockerfile+railway.json),
`backend/` **the omi-derived production Python backend** (memory/task
intelligence — canonical authority under the locked invariants),
`contracts/` (client-compat, parity, spine, …), `product/invariants/`
(24 registered, mostly `locked`, CI-guarded via
`.github/scripts/check_product_invariants.py` + checks-manifest).

- `app/lib/thoth/` exists: room_client (talks to Room1 directly today),
  files_client, watch/earbuds links, imu_forwarder, voice_turn_service,
  pages incl. activity_timeline/tasks/files/devices/wearables.
- `design/agent-plan.md` tasks (BrainClient, desktop edgeDiscovery, hub
  proxy, nav parity) **not implemented** on main — verified: no
  `app/lib/thoth/brain_client.dart`, no
  `desktop/windows/src/main/edgeDiscovery.ts`.
- Locked invariants binding this iteration: INV-CHAT-1 (one kernel-owned
  transcript; backend chat = journal mirror), INV-MEM-1..5 (canonical
  memory/task authority, no UID-cohort routing), INV-AGENT-*
  (control plane), INV-AUTH-1 (Firebase session truth), INV-DATA-1
  (production data-plane continuity — pins production-family artifacts
  to api.omi.me/based-hardware; the `thoth` profile is the thothcraft
  data plane), INV-CAP-1 (pendant audio retention).
- Firebase: apps authenticate via Firebase Auth (`thothcraft` project);
  brain accepts Firebase ID tokens (D5). Google-only OAuth is the brain
  broker's flow — these coexist, see DECISIONS D5/D13.

## 10. Known baseline failures & doc-vs-runtime conflicts

Baseline re-run on gad-c 2026-12-03 (uv, CPython 3.12.16, latest-resolved
deps — `requirements.txt` is unpinned `>=`):
**5 failed / 215 passed / 2 skipped**. Docker not required.

| # | Item | Class | Disposition |
|---|---|---|---|
| K1 | `test_ws_event_frames_and_room_cache` | `[stale]` recorded fail (Windows path evidence) | **PASSES on Linux/py3.12** — classified env-specific, not a baseline failure |
| K2 | `test_bundle_capabilities_reflect_live_sensors` | `[live]` confirmed fail | real defect: occupancy capability returns `unavailable` with live IMU evidence present — impl commit `ca984db5` (require live calibrated evidence) vs test expectations; triage Agent 2 |
| K3 | Two tunnel designs (node_ws vs edge tunnel) | `[repo]` conflict | resolved DECISIONS D1 |
| K3b | `test_repeated_identical_builds_are_stable` | `[live]` new | context_builder seed edge count 5≠6 — same cluster |
| K3c | `test_seed_creates_ownership_and_placement_edges` | `[live]` new | same cluster (seed_devices edges) |
| K3d | `test_seed_placement_follows_owner_place` | `[live]` new | same cluster |
| K3e | `test_automation.py::test_engine_whispy_expr_condition` | `[live]` new | whispy `when.expr` rule evaluation defect |
| K4 | HS256 vs RS256 JWT | `[repo]` pending migration | DECISIONS D2 |
| K5 | Task dir layout (node vs target spec) | `[repo]` conflict | DECISIONS D3 |
| K6 | Supabase storage still live | `[repo]+[doc]` | DECISIONS D4 |
| K7 | Necklace IMU claims in old docs | `[doc]` conflict | resolved by ble-contract: necklace record-only, watch is IMU source |
| K8 | Legacy Firebase auth path vs Google-only | `[repo]` | DECISIONS D5/D14 |

## 11. Omi feature surface `[repo]` — @apps b08597dd (added for D15)

- Client call sites per route family are in
  `contracts/omi-compat/route-matrix.yaml` (103 families: S2 26, S3 41,
  S4 10, cloud 8, not_supported 18). Highest macOS counts: `/v1/users`,
  `/v1/conversations`, `/v1/mcp`, `/v1/apps`, `/v1/dev`, `/v1/goals`,
  `/v3/memories`, `/v1/action-items`, `/v4/listen`.
- Stays on the client (no backend work): screen capture/OCR, local file
  index, app-usage tracking, mic/system audio capture, local tools/MCP in
  `~/.omi`, macOS on-device STT and local inference, kernel journal.
- `apps/backend` depends on Firestore, Redis, GCS, Firebase Auth, Pinecone,
  Typesense, Modal and hosted STT/LLM providers; its `OMI_ENV_STAGE=offline`
  mode is a hermetic test harness (fake providers), not a deployable edge.
- macOS has two backend bases (`DesktopBackendEnvironment.swift`: Python API
  + desktop-backend on Cloud Run, which serves desktop chat/proxy/realtime/
  TTS routes). The committed Electron `.env.example` still targets
  `api.omi.me` and Omi's Firebase project.
- Railway runs the brain monolith (`railway.toml`, `api.thothcraft.com`);
  target is cloud profile only (D15).
