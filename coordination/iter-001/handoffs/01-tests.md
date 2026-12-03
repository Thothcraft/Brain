# Handoff — Agent 1 → Agents 2/3

**Status: PARTIAL** — suite authored and RED against base (expected: `server.main.create_app` absent);
baseline on gad-c recorded in `acceptance/baseline/`. Live/hardware/manual lanes report BLOCKED until
their env/devices exist.

- Run: `coordination/iter-001/acceptance/run.sh` (see `EXECUTION.md`).
- Implementation contract surfaced by the suite: `server.main.create_app(profile)`; endpoints per
  `contracts/` + `contracts/omi-compat/`; `/v1/conversations/from-segments` for OMI-F4 seeding.
- Mandatory for release: BR-*, IOT-*, WSP-F1a, MS-1..6, OMI-F1..F6, F11, N1, N2. Tracked: OMI-F7..F10 (`-m tracked`).
- Do not edit `acceptance/`; spec gaps go to Agent 0.
- Proposed `test_sha`: the commit that adds baseline results (Agent 0 records in manifest).
