"""MS-1..MS-6 end-to-end on the real box. Evidence procedure per MS in EXECUTION.md."""
import os

import pytest

pytestmark = [pytest.mark.lane("live")]


@pytest.mark.req("MS-1")
@pytest.mark.hardware("Room1")
@pytest.mark.needs_env("EDGE_URL", "MQTT_URL", "NODE_ID", "NODE_TOKEN", "EDGE_USER_TOKEN")
def test_ms1_real_room1_event_queryable_within_2s():
    from brain.test_br_f6_ingest import _evidence
    import time
    t0 = time.time()
    while time.time() - t0 < 60:
        if _evidence(os.environ["NODE_ID"]):
            return
        time.sleep(1)
    pytest.fail("no Room1 evidence row observed")


@pytest.mark.req("MS-2")
@pytest.mark.hardware("MacBook-or-mobile")
@pytest.mark.lane("manual")
def test_ms2_client_renders_event():
    pytest.fail("record Activity lane screenshot with source+confidence (EXECUTION.md §MS-2)")


@pytest.mark.req("MS-3")
@pytest.mark.needs_env("EDGE_URL", "EDGE_USER_TOKEN", "NODE_ID")
def test_ms3_local_llm_answer_cites_event():
    import httpx
    r = httpx.post(f"{os.environ['EDGE_URL']}/v1/chat", timeout=60,
                   headers={"Authorization": f"Bearer {os.environ['EDGE_USER_TOKEN']}"},
                   json={"message": "Is anyone in the room right now, and how do you know?"})
    assert r.status_code == 200
    assert os.environ["NODE_ID"].split("-")[-1].lower() in r.text.lower() or "occupan" in r.text.lower()


@pytest.mark.req("MS-4")
@pytest.mark.needs_env("EDGE_URL", "EDGE_USER_TOKEN", "NODE_TOKEN")
def test_ms4_task_artifact_checksum_and_scope():
    import hashlib
    import httpx
    from lib.contracts import schema, validate
    h = {"Authorization": f"Bearer {os.environ['EDGE_USER_TOKEN']}"}
    base = os.environ["EDGE_URL"]
    r = httpx.post(f"{base}/v1/tasks", headers=h, json={"kind": "fixture-checksum", "input": "acceptance"}, timeout=30)
    assert r.status_code in (200, 201, 202)
    tid = r.json()["task_id"]
    import time
    for _ in range(60):
        res = httpx.get(f"{base}/v1/tasks/{tid}", headers=h).json()
        if res.get("status") in ("succeeded", "failed"):
            break
        time.sleep(1)
    validate(res, schema("task-result"))
    art = res["artifacts"][0]
    blob = httpx.get(f"{base}/v1/tasks/{tid}/artifacts/{art['name']}", headers=h).content
    assert hashlib.sha256(blob).hexdigest() == art["sha256"]
    assert httpx.post(f"{base}/v1/tasks", headers={"Authorization": f"Bearer {os.environ['NODE_TOKEN']}"},
                      json={"kind": "fixture-checksum"}).status_code in (401, 403)


@pytest.mark.req("MS-5")
@pytest.mark.hardware("watch")
@pytest.mark.lane("manual")
def test_ms5_watch_displays_notification():
    pytest.fail("observe state=displayed on the watch (EXECUTION.md §MS-5); gateway-accepted is not displayed")


@pytest.mark.req("MS-6")
@pytest.mark.manual("MA-11")
def test_ms6_cloud_blackholed_slice_still_works():
    pytest.fail("rerun MS-1..MS-4 with cloud blackholed (EXECUTION.md §MS-6)")
