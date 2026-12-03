import pytest

from lib import brain
from lib.contracts import schema, validate

pytestmark = [pytest.mark.req("BR-F3"), pytest.mark.lane("inproc")]


@pytest.mark.parametrize("kind", ["edge", "node"])
def test_register_response_contract(cloud, kind):
    reg = brain.register(cloud, kind, f"acc-{kind}-1")
    validate(reg, schema("edge-register")["definitions"]["response"])
    assert reg["node_id"] and reg["token"]
    if kind == "node":
        assert reg["mqtt"]["username"] == reg["node_id"] and reg["mqtt"]["password"]


def test_register_requires_bearer(cloud):
    assert cloud.post("/v1/edge/register", json={"kind": "node", "name": "x", "hostname": "x.local"}).status_code == 401


def test_nodes_list_contains_registered(cloud):
    reg = brain.register(cloud, "node", "acc-node-list")
    r = cloud.get("/v1/edge/nodes", headers=brain.bearer(brain.user_token(1)))
    assert r.status_code == 200
    body = r.json()
    ids = [n["node_id"] for n in (body["nodes"] if isinstance(body, dict) else body)]
    assert reg["node_id"] in ids


def test_nodes_isolated_per_user(cloud):
    reg = brain.register(cloud, "node", "acc-node-a-only", uid=1)
    body = cloud.get("/v1/edge/nodes", headers=brain.bearer(brain.user_token(2))).json()
    ids = [n["node_id"] for n in (body["nodes"] if isinstance(body, dict) else body)]
    assert reg["node_id"] not in ids


def test_node_token_cannot_call_user_api(edge, cloud):
    reg = brain.register(cloud, "node", "acc-node-scope")
    assert edge.get("/v1/users/profile", headers=brain.bearer(reg["token"])).status_code in (401, 403)
