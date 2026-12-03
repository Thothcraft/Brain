# Assignment — Agent 3 (Apps: Flutter + desktop + hub)

**Owns:** `thothcraft-apps` working tree; `handoffs/03-apps.md`.
**Branch:** `agent/apps-edge-first` → PR to `main` (merge commit).
**Implement against:** pinned acceptance SHA + `contracts/` +
`iot/docs/ble-contract.md` + `product/invariants/` (cite IDs per PR rules).

## Tasks (design/agent-plan.md tasks 1–7) with deltas

- BrainClient + desktop edgeDiscovery + hub proxy/health per plan —
  resolution order & contract table are **frozen** (see contracts/).
- Navigation parity uses PRODUCT_SPEC destinations
  (Home/Activity/Tasks/Devices/Notes/Settings + Hub/dashboards), not the
  older Timeline/Files/Context naming — map: Timeline→Activity,
  Files→Notes+Files split per spec §3. Stubs labeled where backend absent.
- Watch notification path: client-side gateway per
  `contracts/schemas/notification-envelope.schema.json` (MS-5);
  delivery state must be observed, not assumed.
- Task UI: reads status vocabulary + artifact checksums from
  `task-result.schema.json` (MS-4 download+verify).
- Do not introduce new Firestore/backend writes (D13/D14); new surfaces
  read via brain endpoints.
- Invariant citations per `product/invariants/README.md`; use
  `scripts/pr-preflight`.
- Branding leftovers + release workflows per plan tasks 5–6.

## Definition of done

Pinned acceptance green for Agent-3-owned reqs (MS-2, MS-5 client side);
`test.sh`/vitest/tsc checks green; no invariant-guard regressions.

## Omi absorption (OMI-F6 + S3/S4 client work; D16, D18)

Branch `agent/apps-macos-edge` (macOS first), then Flutter, then Electron.
Both macOS bases via BrainClient; capability gating; zero Omi-cloud calls
in thoth builds (network capture as evidence); Settings › Integrations for
Calendar/Gmail consent + revoke; realtime voice UI on Agent 2's protocol.
