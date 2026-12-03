"""Room-node MQTT behavior, observed on a real broker (fixture sensors allowed unless hardware-marked)."""
import json
import os
import subprocess
import time
import uuid
from urllib.parse import urlparse

import pytest

from lib.contracts import schema, validate

pytestmark = [pytest.mark.lane("live"), pytest.mark.needs_env("MQTT_URL", "NODE_ID", "MQTT_OBSERVER_USER", "MQTT_OBSERVER_PASS")]


def _client(on_msg=None):
    import paho.mqtt.client as mqtt
    u = urlparse(os.environ["MQTT_URL"])
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"acc-{uuid.uuid4().hex[:6]}")
    c.username_pw_set(os.environ["MQTT_OBSERVER_USER"], os.environ["MQTT_OBSERVER_PASS"])
    if on_msg:
        c.on_message = on_msg
    c.connect(u.hostname, u.port or 1883)
    c.loop_start()
    return c


def _collect(topic, seconds):
    got = []
    c = _client(lambda _c, _u, m: got.append((time.time(), m.topic, m.payload)))
    c.subscribe(topic, qos=1)
    time.sleep(seconds)
    c.loop_stop()
    return got


@pytest.mark.req("IOT-F1")
def test_occupancy_envelopes_published_and_valid():
    node = os.environ["NODE_ID"]
    got = _collect(f"thoth/{node}/occupancy.v1", float(os.environ.get("IOT_OBSERVE_S", "15")))
    assert got, "no occupancy.v1 envelopes observed"
    for _, _, payload in got:
        env = json.loads(payload)
        validate(env, schema("mqtt-envelope"))
        validate(env["data"], schema("occupancy-event"))


@pytest.mark.req("IOT-F1")
@pytest.mark.hardware("Room1")
def test_capture_to_broker_latency_le_2s():
    got = _collect(f"thoth/{os.environ['NODE_ID']}/occupancy.v1", 20)
    lat = [t - json.loads(p)["ts"] for t, _, p in got]
    assert lat and max(lat) <= 2.0, lat


@pytest.mark.req("IOT-F2")
@pytest.mark.needs_env("BROKER_STOP_CMD", "BROKER_START_CMD")
def test_buffer_through_broker_outage_and_dedup():
    subprocess.run(os.environ["BROKER_STOP_CMD"], shell=True, check=True)
    time.sleep(float(os.environ.get("IOT_OUTAGE_S", "20")))
    subprocess.run(os.environ["BROKER_START_CMD"], shell=True, check=True)
    time.sleep(3)
    got = _collect(f"thoth/{os.environ['NODE_ID']}/occupancy.v1", 30)
    ts = [json.loads(p)["ts"] for _, _, p in got]
    assert ts, "nothing delivered after reconnect"
    assert len(ts) == len(set(ts)), "duplicate envelopes after backfill"
    assert min(ts) < time.time() - 30, "outage window not backfilled"


@pytest.mark.req("IOT-F11")
@pytest.mark.parametrize("action,ok", [("actuate", True), ("acceptance-unknown-action", False)])
def test_command_ack(action, ok):
    node = os.environ["NODE_ID"]
    acks = []
    c = _client(lambda _c, _u, m: acks.append(json.loads(m.payload)))
    c.subscribe(f"thoth/{node}/cmd/{action}/ack", qos=1)
    env = {"v": 1, "ts": time.time(), "node_id": node, "subject": f"cmd/{action}",
           "data": {"id": os.environ.get("IOT_ACTUATOR_ID", "acceptance-noop"), "op": "noop", "request_id": uuid.uuid4().hex}}
    c.publish(f"thoth/{node}/cmd/{action}", json.dumps(env), qos=1)
    deadline = time.time() + 3
    while time.time() < deadline and not acks:
        time.sleep(0.1)
    c.loop_stop()
    assert acks, "no ack within 3 s"
    status = acks[0]["data"].get("status")
    assert status in ("success", "failure", "error")
    assert (status == "success") == ok or (not ok and status in ("failure", "error"))
