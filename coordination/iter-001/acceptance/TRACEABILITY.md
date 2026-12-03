# TRACEABILITY — requirement → test → oracle

| Req | Tests | Oracle (REQUIREMENTS acceptance) | Hardware |
|---|---|---|---|
| BR-F1 | brain/test_br_f1_auth.py | GET /v1/auth/authorize returns Google URL; callback+token round-trip on test account; POST password login → 410 |  |
| BR-F2 | brain/test_br_f2_jwks.py | GET /v1/auth/jwks.json → keys[{kty:RSA,n,e,kid,alg:RS256,use:sig}]; fresh token verifies offline against JWKS; legacy HS256 token still accepted until expiry |  |
| BR-F3 | brain/test_br_f3_register.py | POST /v1/edge/register {kind:edge/node} → {node_id,token,mqtt{username,password}}; node token verifies; 401 without bearer; GET /v1/edge/nodes lists it |  |
| BR-F4 | brain/test_br_f4_relay.py | WS /edge/tunnel accepts edge token, rejects node token; ANY /v1/relay/health round-trips through live tunnel; 503 {'detail':'edge offline'} with no tunnel; 504  |  |
| BR-F6 | brain/test_br_f6_ingest.py | thoth/<node>/occupancy.v1 envelope → context evidence row; malformed envelope rejected, no crash |  |
| BR-F15 | brain/test_br_f15_compat.py | existing app-compat suite green under BRAIN_PROFILE=edge |  |
| BR-N7 | brain/test_br_n7_profiles.py | BRAIN_PROFILE=cloud → context/files route 404, /v1/auth/authorize 200; BRAIN_PROFILE=edge → both respond; full → all respond |  |
| IOT-F1 | iot/test_iot.py | edge_bus publishes occupancy.v1 envelope to thoth/<node>/… on live sense loop; measured capture→broker latency ≤2s on LAN |  |
| IOT-F2 | iot/test_iot.py | broker killed → local recording continues; on restart, retained/buffered events delivered once (dedup) |  |
| IOT-F11 | iot/test_iot.py | thoth/<node>/cmd/actuate → actuator invoked → ack w/ explicit success/failure; unknown action → error ack |  |
| WSP-F1a | whispy/test_wsp_f1a.py | contracts/schemas/mqtt-envelope.schema.json + one fixture per published subject; fixtures validate against schema in whispy tests |  |
| MS-1 | milestone/test_milestones.py | live occupancy.v1 on broker → context row queryable via API within 2s | Room1 |
| MS-2 | milestone/test_milestones.py | client shows event on Activity lane w/ source+confidence | MacBook-or-mobile |
| MS-3 | milestone/test_milestones.py | chat query → tool/context fetch of the event → answer cites it; runs with cloud disconnected |  |
| MS-4 | milestone/test_milestones.py | POST task → workspace layout per spec → result.json + sha256 artifact; client downloads artifact; checksum verified; wrong-scope token rejected |  |
| MS-5 | milestone/test_milestones.py | task completion → notification envelope → observed state=displayed on watch; body privacy-filtered; 'gateway accepted' never counts as displayed | watch, phone-or-room1-gateway |
| MS-6 | milestone/test_milestones.py | cloud blackholed: MS-1..MS-4 still pass; reconnect → no dup events; node token cannot call user APIs; expired JWT rejected; pre-existing suites not worse than r |  |
| IT-C1 | this suite at pinned test_sha | acceptance/ pinned at a SHA recorded in manifest.json before agent2/3 begin |  |
| IT-C2 | baseline/ | brain+room-node+whispy suites run; K1/K2 classified real-fail vs env |  |
| OMI-F1 | omi/test_omi_f1_capabilities.py | response validates against contracts/omi-compat/capabilities.schema.json; every route-matrix family appears; not_supported families return 501 code=not_supporte |  |
| OMI-F2 | omi/test_omi_f2_identity.py | S2 identity/profile families return shapes accepted by macOS decoders (fixture replay) |  |
| OMI-F3 | omi/test_omi_f3_listen.py | recorded audio fixture → partial segment ≤ 2 s after speech, final transcript WER within recorded bound; close 1000 finalizes a conversation; 1001 keeps it in p |  |
| OMI-F4 | omi/test_omi_f4_conversations.py | finalized fixture conversation gets title/overview/action items; memories proposed via D6 typed changes; /v1/conversations, /v3/memories, /v1/action-items shape |  |
| OMI-F5 | omi/test_omi_f5_chat.py | SSE first token p95 < 2 s on gad-c (BR-N5 provisional); answer cites a seeded conversation; INV-CHAT-1 respected: kernel journal stays the transcript authority  |  |
| OMI-F6 | apps/test_omi_f6_macos.py | sign-in → live transcript → finalized conversation → memory → grounded chat on the MacBook against gad-c; network capture shows zero requests to *.omi.me / omia | macbook |
| OMI-F7 | omi/test_omi_tracked.py | each S3 family native or degraded in capabilities with fixture replay passing for native ones |  |
| OMI-F8 | omi/test_omi_tracked.py | round-trip voice turn on LAN with end-of-speech → first audio ≤ 1.5 s (provisional, measure first); barge-in stops playback |  |
| OMI-F9 | omi/test_omi_tracked.py | test Google account (MA-7): calendar events and gmail threads retrievable by chat tools; refresh token absent from cloud DB and logs; revoke removes access; sen |  |
| OMI-F10 | omi/test_omi_tracked.py | MCP client lists tools and calls one read tool; wrong-scope token rejected |  |
| OMI-F11 | omi/test_omi_f11_tunnel_v2.py | frames validate against tunnel-frame.v2.schema.json; v1 frames still accepted; /v4/listen via cloud relay delivers partials; tunnel drop → client sees 1001 and  |  |
| OMI-N1 | omi/test_omi_n1_egress.py | egress-denied run of S2 suite passes; import check fails build if firebase_admin loads under BRAIN_PROFILE=edge |  |
| OMI-N2 | omi/test_omi_n2_matrix.py | python3 contracts/omi-compat/gen_route_matrix.py <apps> diff is empty and has no 'tier: triage' |  |
