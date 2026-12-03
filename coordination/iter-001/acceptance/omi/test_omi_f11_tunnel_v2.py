import json
import threading
import time

import jsonschema
import pytest

from lib import brain
from lib.contracts import CONTRACTS, schema, validate

pytestmark = [pytest.mark.req("OMI-F11"), pytest.mark.lane("inproc")]


def test_v2_schema_accepts_v1_frames():
    v2 = json.loads((CONTRACTS / "schemas" / "tunnel-frame.v2.schema.json").read_text())
    validate({"id": "1", "method": "GET", "path": "/health"}, v2)
    validate({"type": "stream_open", "stream_id": "s1", "path": "/v4/listen", "kind": "ws"}, v2) if "stream_open" in json.dumps(v2) else None


def test_stream_frames_carry_sse_through_relay(cloud):
    reg = brain.register(cloud, "edge", "acc-edge-v2")
    v2 = json.loads((CONTRACTS / "schemas" / "tunnel-frame.v2.schema.json").read_text())
    seen = {}

    def edge_side():
        with cloud.websocket_connect(f"/edge/tunnel?token={reg['token']}&v=2") as ws:
            seen["up"] = True
            f = json.loads(ws.receive_text())
            validate(f, v2)
            seen["open"] = f
            sid = f.get("stream_id") or f.get("id")
            ws.send_text(json.dumps({"type": "stream_accept", "stream_id": sid, "status": 200,
                                     "headers": {"content-type": "text/event-stream"}}))
            for i in range(3):
                ws.send_text(json.dumps({"type": "stream_data", "stream_id": sid, "seq": i,
                                         "data_b64": __import__("base64").b64encode(f"data: {i}\n\n".encode()).decode()}))
            ws.send_text(json.dumps({"type": "stream_close", "stream_id": sid, "code": 1000}))
            time.sleep(0.5)

    t = threading.Thread(target=edge_side, daemon=True)
    t.start()
    while not seen.get("up"):
        time.sleep(0.05)
    with cloud.stream("POST", "/v1/relay/v2/messages", json={"text": "hi"},
                      headers=brain.bearer(brain.user_token(1))) as r:
        body = "".join(r.iter_text())
    assert r.status_code == 200 and body.count("data:") == 3
