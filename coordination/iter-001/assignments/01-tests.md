# Assignment — Agent 1 (Test specification)

**Owns:** `coordination/iter-001/acceptance/` + `handoffs/01-tests.md` on
branch `team/iter-001/coordination`. No product-code ownership.
**Reads:** REQUIREMENTS.yaml, contracts/, TARGET_ARCHITECTURE.md,
DECISIONS.md, repo agent-plans.

## Build

Runnable acceptance suite for every `status: frozen` requirement, organized
per requirement ID (one dir or test module each):

- BR-F2/F3/F4, BR-N7, BR-F6, BR-F15 — brain (pytest, Starlette TestClient;
  build app via factory, no import-time globals).
- IOT-F1/F2/F11 — room-node (pytest, mocked paho/httpx).
- WSP-F1a — whispy contracts validation.
- MS-1..MS-6 — milestone E2E: scripted scenario harness
  (synthetic fixture publishers where hardware absent; mark each check
  mandatory-hardware vs fixture-eligible per REQUIREMENTS `hardware:` key).

## Also required

- Re-run existing suites (brain `pytest tests`, room-node `pytest -q tests`,
  whispy per-package tests, apps `bash test.sh` if toolchain present) →
  `acceptance/baseline/` results + classify K1/K2 (SYSTEM_STATE §10).
- `EXECUTION.md` guide, `checksums.txt` (sha256 of every test file),
  `TRACEABILITY.md` (req → test → expected oracle → how hardware evidence
  is obtained).
- Fixture copies of `contracts/` (vendor, don't symlink).
- Acceptance oracle per mandatory feature must define what counts as real
  (e.g. MS-1 requires a live broker + real envelope, not a mocked row).

## Gate

Pin suite SHA in `manifest.json.test_sha` field proposal → Agent 0 records.
Agents 2/3 implement only against the pinned revision. You do not
edit product code; genuine spec gaps go to Agent 0 as a structured request.
