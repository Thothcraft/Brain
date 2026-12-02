# thothcraft-brain — requirements

One FastAPI codebase, two deployment profiles (`BRAIN_PROFILE`):

- **cloud** (Railway): identity, accounts, subscriptions, device/edge
  registry, off-LAN relay. Thin — no user media, no inference.
- **edge** (mini PC, 30+ GB RAM, Docker Compose): system of record and all
  compute — LLM, speech, fusion, files, timeline, automations.

## Functional requirements

| ID | Requirement | Profile |
|---|---|---|
| BR-F1 | Google-only sign-in through the OAuth broker (`/v1/auth/authorize`, `/v1/auth/callback`, `/v1/auth/token`, `/v1/auth/google`); password endpoints return 410 | cloud |
| BR-F2 | Issue JWTs and publish verification keys (`/v1/auth/jwks.json`) so edges validate tokens offline | cloud |
| BR-F3 | Register edge brains and room nodes (`/v1/edge/register`) and issue scoped tokens | cloud |
| BR-F4 | Relay app requests to a user's edge over an edge-initiated WSS tunnel (`/edge/tunnel`) when the app is off-LAN | cloud |
| BR-F5 | Subscriptions/entitlements (Stripe) and account deletion/privacy exports | cloud |
| BR-F6 | Ingest node events from MQTT (`thothcraft-iot/docs/mqtt-topics.md`) into the context store | edge |
| BR-F7 | Occupancy / activity / localization fusion (radar, CSI, BLE, IMU) with models served on edge | edge |
| BR-F8 | Chat agent with tools (files, timeline, tasks, smart home, browsing, coding) via LiteLLM → Ollama (local) or Anthropic (opt-in lane) | edge |
| BR-F9 | Speech: faster-whisper STT, Piper/Kokoro TTS | edge |
| BR-F10 | Files service: notes vault, rclone remotes (Google Drive, OneDrive), device remotes (desktop LAN servers, KDE Connect) | edge |
| BR-F11 | Physical + digital timeline storage and query (1 Hz sensing history, activity lanes) | edge |
| BR-F12 | Initiator: rules/automations over context, notifications via ntfy, actuation via MQTT commands / Home Assistant | edge |
| BR-F13 | Office assistance: Gmail/Calendar integrations, meeting summaries | edge |
| BR-F14 | Encrypted backups of the edge DB and vault metadata (restic → cloud drive) | edge |
| BR-F15 | All existing app-compat endpoints keep working under the edge profile | edge |

## Non-functional requirements

| ID | Requirement |
|---|---|
| BR-N1 | Edge works fully offline on LAN (except cloud-only lanes); cloud outage never blocks local use |
| BR-N2 | Cloud DB = Railway Postgres; edge DB = Postgres + pgvector. No Supabase, no Pinecone. |
| BR-N3 | Open-source services only on edge (Postgres, Mosquitto, Ollama, LiteLLM, faster-whisper, Piper, Syncthing, ntfy, Home Assistant, Playwright, SearXNG, restic) |
| BR-N4 | Password vaults are never decrypted server-side |
| BR-N5 | p95 chat first token < 2 s on edge with a local 7–14B model; STT realtime factor < 0.5 on CPU |
| BR-N6 | Secrets via env only (Railway variables / edge `.env`), never committed |
| BR-N7 | Every router declares its profile; tests assert profile gating |
