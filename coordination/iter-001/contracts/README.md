# contracts/ — iter-001 contract package (frozen by Agent 0)

Versioning: append-only within a major; breaking change ⇒ `v2` schema/file
name, never mutate a frozen file. Agent 1 pins this dir's SHA in
`acceptance/` before Agents 2/3 implement against it.

## Owned here (frozen)

| Schema | Binds |
|---|---|
| health, jwks, edge-register, tunnel-frame | brain edge/cloud contract (agent-plan table) |
| mqtt-envelope | canonical copy of iot `docs/mqtt-topics.md` envelope; Agent 2 vendors it into `whispy/contracts/schemas/` (single source = whispy once published; this copy is the frozen iteration reference) |
| occupancy-event | occupancy.v1 data payload (milestone MS-1) |
| task-manifest, task-result | edge task workspace layout + frozen status vocabulary (D3) |
| notification-envelope | unified notification pipeline + delivery states |

## Referenced, not duplicated (owners live elsewhere)

- whispy `contracts/schemas/*.schema.json` (15) — evidence/observation/
  prediction/action/device/minute formats.
- iot `docs/mqtt-topics.md` — subject catalog + QoS/retain table.
- iot `docs/ble-contract.md` — BLE names/UUIDs (binding for firmware+apps).
- brain `server/v1/app_compat.py` + apps `contracts/client-compat/` —
  released-client wire shapes (locked; do not change).

## Semantics (all endpoints)

- Errors: `{"detail": str, "code"?: str}`; 401 bad creds, 403 wrong scope,
  404 unknown, 409 conflict, 422 schema-invalid, 429 rate-limited,
  503 dependency-offline, 504 timeout.
- Timeouts: relay 30 s; edge RPC from node ≤3 s; health probe 1.5 s.
- Idempotency: POSTs that create resources accept idempotency keys or are
  naturally keyed (task_id, node_id); retries must not duplicate effects.
- Payload caps: tunnel frame body ≤ 1 MiB; MQTT envelope ≤ 64 KiB;
  file upload goes through resumable_upload, not tunnel frames.
- Permission scopes: user-JWT > node-token (MQTT+node-RPC only) > edge-token
  (tunnel only). No scope elevation via relay.
