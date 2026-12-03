# Handoff — Agent 0 → Agent 1

**Status: PARTIAL** — contract package complete and frozen locally;
GitHub push (authoritative copy) pending MA-4; hardware inventory
incomplete pending MA-5/6.

## Exact refs

- Coordination: `thothcraft-brain` branch `team/iter-001/coordination`,
  dir `coordination/iter-001/`, base `519d5a913af8`. Fetch this branch
  once pushed (MA-4); until then use the local checkout on `gad-c` at
  `/home/gad/Desktop/thothcraft/thothcraft-brain`.
- Base SHAs: see `manifest.json.base_commits` — work from these.

## What you (Agent 1) do

`assignments/01-tests.md` — build `acceptance/` for every frozen
requirement in `REQUIREMENTS.yaml`; re-run existing suites; classify
baseline failures K1/K2; propose `test_sha` for manifest.

## Commands / env you need

- Blocked on MA-2 (pip/venv) for running anything; you can author tests
  before that. Report toolchain gaps as structured requests to Agent 0 —
  do not request user actions independently.
- Test env vars: `SECRET_KEY=<random>`, `SESSION_SECRET=<random>`,
  `DATABASE_URL=sqlite:///` (dev); never real secrets.
- Hardware: only Room1 is mandatory for MS-1; until MA-5 lands, author
  the test and mark it `hardware-blocked` — never simulate a PASS.

## Acceptance oracle summary

- BR-F4 relay: TestClient websocket fake-edge round-trip; 503 w/o edge.
- IOT-F1: live mosquitto (or mocked paho for unit tier) envelope shape +
  ≤2s budget measured where possible.
- MS-4: artifact sha256 must match result.json; wrong-scope token → 403.
- MS-6: cloud-blackhole scenario — local ops continue on cached JWKS.

## Known baseline failures (do not mask; classify)

- `test_node_channel.py::test_ws_event_frames_and_room_cache` (recorded)
- `test_context_builder.py::test_bundle_capabilities_reflect_live_sensors` (doc-claimed)

## Unresolved / watch items

- D13 authority split is `proposed` — treat as binding for tests
  (tests must not assert writes into omi-kernel stores).
- JWT dual-verify window bound = access-token TTL; verify TTL in
  `server/auth.py` and encode it in the test.
- `subject` regex in mqtt-envelope requires `.vN` suffix — `state` LWT
  payload is a plain string, intentionally outside the envelope schema.
