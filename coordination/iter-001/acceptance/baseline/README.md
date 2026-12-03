# Baseline (IT-C2)

Pre-existing suites at the base SHAs, run on gad-c (Linux, CPython 3.12 via uv).
Raw logs: `baseline/*.log`. Classification: **K1** environment-only, **K2** real defect on main.
Agents 2/3 must not make these worse; Agent 4 compares against this table.

## Results (2026-12-03, gad-c)

| Suite | Base SHA | Result | Failures → class |
|---|---|---|---|
| brain `tests/` | thothcraft-brain 4f3669db | 215 pass / 5 fail / 2 skip | `test_automation::test_engine_whispy_expr_condition` → K1-suspect (whispy SDK not in brain env); `test_context_builder::{bundle_capabilities_reflect_live_sensors, repeated_identical_builds_are_stable, seed_creates_ownership_and_placement_edges, seed_placement_follows_owner_place}` → K2 (logic) |
| room-node `tests/` | thothcraft-iot 75cdd17a (+1 dirty) | 221 pass / 3 fail; `test_model_runtime.py` not collected | `test_model_runtime` → K1 (torch absent); `OccupancyTests::{radar_peak_gate…, range_angle_products…}` + 1 → K2-suspect |
| whispy `packages/whispy/tests` | whispy bd9802b | 143 pass / 1 fail / 2 skip | `test_demo2_orchestration_capture_and_stt` → K1 (numpy absent for whisper-stt) |
| acceptance (this suite) vs base | — | RED: `server.main.create_app` missing; whispy MQTT envelope schema/fixtures missing; macOS thoth branch missing | expected — implementation pending |
| apps | — | not run | BLOCKED: Swift/Xcode toolchain only on MacBook |
