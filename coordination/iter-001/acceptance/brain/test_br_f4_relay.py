import base64
import json
import threading
import time

import pytest
from starlette.websockets import WebSocketDisconnect

from lib import brain
from lib.contracts import schema, validate

pytestmark = [pytest.mark.req("BR-F4"), pytest.mark.lane("inproc")]


def test_tunnel_rejects_node_token(cloud):
    reg = brain.register(cloud, "node", "acc-node-tunnel")
    with pytest.raises(WebSocketDisconnect):
        with cloud.websocket_connect(f"/edge/tunnel?token={reg['token']}") as ws:
            ws.receive_text()


def test_relay_without_tunnel_is_503(cloud):
    r = cloud.get("/v1/relay/health", headers=brain.bearer(brain.user_token(2)))
    assert r.status_code == 503 and r.json()["detail"] == "edge offline"


def test_relay_round_trip_through_tunnel(cloud):
    reg = brain.register(cloud, "edge", "acc-edge-tunnel")
    seen = {}

    def edge_side():
        with cloud.websocket_connect(f"/edge/tunnel?token={reg['token']}") as ws:
            seen["up"] = True
            frame = json.loads(ws.receive_text())
            validate(frame, schema("tunnel-frame"))
            seen["req"] = frame
            body = base64.b64encode(json.dumps({"ok": True, "profile": "edge", "version": "acc"}).encode()).decode()
            ws.send_text(json.dumps({"id": frame["id"], "status": 200,
                                     "headers": {"content-type": "application/json"}, "body_b64": body}))
            time.sleep(0.5)

    t = threading.Thread(target=edge_side, daemon=True)
    t.start()
    for _ in range(50):
        if seen.get("up"):
            break
        time.sleep(0.1)
    r = cloud.get("/v1/relay/health", headers=brain.bearer(brain.user_token(1)))
    t.join(5)
    assert seen["req"]["path"] == "/health" and seen["req"]["method"] == "GET"
    assert r.status_code == 200 and r.json()["profile"] == "edge"
