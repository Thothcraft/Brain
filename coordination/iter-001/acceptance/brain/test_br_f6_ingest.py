import json
import time
import uuid

import pytest

from lib.contracts import fixture

pytestmark = [pytest.mark.req("BR-F6"), pytest.mark.lane("live"), pytest.mark.needs_env("MQTT_URL", "EDGE_URL", "EDGE_USER_TOKEN", "NODE_ID", "NODE_TOKEN")]


def _mqtt():
    import os
    from urllib.parse import urlparse
    import paho.mqtt.client as mqtt
    u = urlparse(os.environ["MQTT_URL"])
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"acc-{uuid.uuid4().hex[:6]}")
    c.username_pw_set(os.environ["NODE_ID"], os.environ["NODE_TOKEN"])
    c.connect(u.hostname, u.port or 1883)
    c.loop_start()
    return c


def _evidence(marker):
    import os
    import httpx
    r = httpx.get(f"{os.environ['EDGE_URL']}/v1/context/evidence", params={"limit": 200},
                  headers={"Authorization": f"Bearer {os.environ['EDGE_USER_TOKEN']}"}, timeout=5)
    r.raise_for_status()
    return [e for e in (r.json().get("evidence", r.json()) if isinstance(r.json(), dict) else r.json())
            if marker in json.dumps(e)]


def test_occupancy_envelope_becomes_evidence_row():
    import os
    node = os.environ["NODE_ID"]
    marker = f"acc-{uuid.uuid4().hex[:8]}"
    data = dict(fixture("occupancy-event.json"), sources=["acceptance", marker])
    env = {"v": 1, "ts": time.time(), "node_id": node, "subject": "occupancy.v1", "data": data}
    c = _mqtt()
    c.publish(f"thoth/{node}/occupancy.v1", json.dumps(env), qos=1).wait_for_publish(5)
    deadline = time.time() + 2.0
    rows = []
    while time.time() < deadline and not rows:
        rows = _evidence(marker)
        time.sleep(0.2)
    c.loop_stop()
    assert rows, "no evidence row within 2 s (MS-1 budget)"


def test_malformed_envelope_rejected_without_crash():
    import os
    import httpx
    node = os.environ["NODE_ID"]
    c = _mqtt()
    for payload in (b"not json", json.dumps({"v": 99}).encode(), b"{" * 70000):
        c.publish(f"thoth/{node}/occupancy.v1", payload, qos=1).wait_for_publish(5)
    c.loop_stop()
    time.sleep(1)
    assert httpx.get(f"{os.environ['EDGE_URL']}/health", timeout=2).json()["ok"] is True
