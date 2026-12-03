# PRODUCT_SPEC — iter-001 UI contracts

Scope: the shared navigation/state contract every client implements.
Wire frames are textual; final pixels are client-native. Apps repo
verification pending (B1) — anything marked `†` is provisional until
`thothcraft-apps` inspection lands.

## 1. Navigation model

Primary destinations (all clients, same order/labels):

`Home` · `Activity` · `Tasks` · `Devices` · `Notes` · `Settings`

Secondary surfaces: `Hub` (remote access), `Edge dashboard` (service
health), `Research dashboard` (sensor workbench). Native chrome may
differ (tab bar vs drawer vs sidebar); **state semantics may not**.

## 2. Shared state contract — every screen implements

| State | Contract |
|---|---|
| loading | skeleton/spinner; never blank; timeout → error state after 15 s |
| empty | explicit empty copy + one primary action; not an error |
| offline | cached data shown with stale banner; writes queue or disable per-screen spec |
| error | human-readable reason + retry; never a stack trace |
| permission-denied | explains which OS/app permission, deep-link to fix, degraded mode listed |
| location precision | chip shows `precise | approximate | off | unknown` wherever location is used |
| notification permission | `granted | provisional | denied | not-requested` surfaced in Settings and inline where delivery matters |

## 3. Screens

### Home — chat surface (single shared chat)

```
┌────────────────────────────────────────────┐
│ ⌂ Thoth            [model ▸] [ctx n msg ▸] │
├────────────────────────────────────────────┤
│  stream: assistant/user/task-cards          │
│  …                                          │
├────────────────────────────────────────────┤
│ [🎤] [📎]  text field            [send]      │
└────────────────────────────────────────────┘
```
- Streaming text/voice, attachments, model picker (local + opt-in cloud
  lane), task cards inline.
- Previous-message limit + token budget controls (Settings › Model/context).
- Swipe-up **clears the display only** — "reset model context" and "delete
  history" are separate destructive actions with confirm.
- Source of truth: conversation store (D6 authority). Wire fields:
  `id, role, text|audio_ref, ts, status(sending|sent|error), model,
  task_ref?, attachments[]`.

### Activity — timeline

```
┌────────────────────────────────────────────┐
│ Activity        [day ▸] [lanes ▾] [loc: ~] │
├────────────────────────────────────────────┤
│ time →                                       │
│ physical ▓▓░░   verbal ░░▓▓   audio ░░░▓     │
│ digital ░▓░░    location ⌖Room1(bldg/zone)  │
├────────────────────────────────────────────┤
│ selected interval: source·confidence·prov.  │
└────────────────────────────────────────────┘
```
- Lanes: physical / verbal / audio / digital + location overlay
  (GPS+accuracy, place, building, room, zone, in/out/unknown).
- Distinguishes observation / inference / user-correction / unknown
  visually (fill vs hatch vs outline vs gap).
- Source of truth: edge context store. Wire fields:
  `ts_start, ts_end, recorded_ts, ingest_ts, lane, kind, source,
  confidence, provenance, subject?, artifact_ref?, policy`.

### Tasks

```
┌────────────────────────────────────────────┐
│ Tasks                      [+ new task]    │
│ ▸ T-20261203-1044  "analyze csi"  running▓ │
│ ▸ T-…                        awaiting_approval │
│ ▸ T-…                        completed ✓   │
├────────────────────────────────────────────┤
│ detail: manifest · progress · artifacts ⬇  │
│         (checksum badge on each artifact)  │
└────────────────────────────────────────────┘
```
- List shows status vocabulary from D3/§6 exactly.
- Detail: manifest summary, live progress, artifact list with
  sha256 badges + download, cancel/retry/approve actions.
- Source: owning service (edge `/v1/tasks`, node `/api/v1/tasks`
  read replica). Wire fields: `id, title, status, progress, created_at,
  route, artifacts[{name, sha256, bytes, url}]`.

### Devices

```
┌────────────────────────────────────────────┐
│ Devices                    [+ pair]        │
│ ● Edge Brain   gad-c        online  v…     │
│ ○ Room1        thoth-room1  offline        │
│ ○ thothWatch               battery n/a     │
├────────────────────────────────────────────┤
│ detail: state·last-seen·caps·version·      │
│ [calibrate] [test] [remote setup]          │
└────────────────────────────────────────────┘
```
- All registered devices incl. Edge/Cloud brains; state, battery/
  capabilities when available, last-seen, version.
- Actions: guided calibration, connectivity test, remote access setup.
- Source: cloud registry `/v1/devices`, `/v1/edge/nodes`; runtime rows
  enriched by edge. Wire fields: `id, kind, name, hostname, online,
  last_seen, version, caps[], battery?`.

### Notes

- Markdown notes w/ backlinks, daily timestamped note, search,
  import/export, offline edit + conflict recovery (copy-on-conflict,
  never silent overwrite).
- Source: edge notes vault. Wire: `id, path, title, mtime, rev, body_md,
  links[], conflict?`.

### Settings

Sections: profile · model/context · memory · privacy/retention · vault ·
notifications · integrations · permissions. Retention and capture
permissions are user-controlled toggles with effect descriptions.

### Hub (power surface)

Remote desktop view/control, files, terminal, diagnostics, task ops —
per-device capability gating; explicit pairing, least privilege, session
revocation, audit. Respects iOS/Android/macOS sandbox limits.

### Edge dashboard / Research dashboard

- Edge: service health, compute (CPU/GPU/RAM/VRAM), model, tasks, devices,
  logs, sync status.
- Research: live raw+derived sensor data, annotation, processing,
  recording, calibration, model deploy/inference, export w/ metadata +
  traceability.

## 4. Notification spec (client-side)

Watch notifications use the §8 envelope; client shows privacy-filtered
body; actions are deep-links to scoped capabilities only. Quiet hours +
expiry enforced client+server side; delivery state observable.

## 5. Preserved paths (do not regress)

- Earbuds double-tap → `VoiceSession` → `/api/v1/voice/turn` capture path.
- Node `task.json` API for shipped clients (D3 adapter).
- omi-kernel app-compat endpoints (`/v2/*`, `/v3/memories`, `/v1` doc
  lists) — wire shapes pinned by existing decoders.

## 6. Omi screens → destinations (D15/D18)

| Omi surface | Destination |
|---|---|
| Conversations list/detail, live transcript | Home history + Activity verbal/audio lanes |
| Chat (desktop + mobile) | Home |
| Memories | Settings › Memory (structured JSON view, D6) |
| Action items, goals, staged tasks | Tasks (Omi action items shown as a separate list from task-runtime cards) |
| Rewind / screen activity, focus | Activity digital lane |
| People, speech profile | Settings › People |
| Integrations (Calendar, Gmail, task apps) | Settings › Integrations (consent + revoke) |
| Realtime voice | Home voice mode |
| Apps marketplace, personas, wrapped, announcements | hidden when capabilities say `not_supported` |

Unsupported or degraded families follow §2 states (labeled, never blank).
