"""S3/S4 tracked requirements (should/could). Failures here do not block S2 release."""
import os

import pytest

from lib import brain

pytestmark = [pytest.mark.tracked, pytest.mark.lane("inproc")]
H = lambda: brain.bearer(brain.user_token(1))


@pytest.mark.req("OMI-F7")
@pytest.mark.parametrize("family", ["/v1/screen-activity", "/v2/files", "/v1/tts", "/v3/speech-profile", "/v1/goals"])
def test_s3_family_native_or_degraded(edge, family):
    caps = edge.get("/v1/edge/capabilities", headers=H()).json()["families"]
    assert caps[family]["state"] in ("native", "degraded")


@pytest.mark.req("OMI-F7")
def test_tts_returns_audio_locally(edge):
    r = edge.post("/v1/tts", json={"text": "hello"}, headers=H())
    assert r.status_code == 200 and r.headers["content-type"].startswith("audio/")


@pytest.mark.req("OMI-F8")
@pytest.mark.lane("manual")
@pytest.mark.needs_env("OMI_LISTEN_WAV")
def test_realtime_voice_turn(edge):
    with edge.websocket_connect("/v2/realtime", headers=H()) as ws:
        with open(os.environ["OMI_LISTEN_WAV"], "rb") as f:
            ws.send_bytes(f.read()[44:])
        got_audio = any(isinstance(ws.receive(), dict) and ws.receive().get("bytes") for _ in range(50))
    assert got_audio


@pytest.mark.req("OMI-F9")
@pytest.mark.manual("MA-7")
def test_google_connectors_with_test_account(edge, cloud):
    assert edge.get("/v1/calendar/events", headers=H()).status_code == 200
    assert "refresh_token" not in cloud.get("/v1/integrations", headers=H()).text


@pytest.mark.req("OMI-F10")
def test_mcp_lists_tools_and_rejects_wrong_scope(edge, cloud):
    r = edge.post("/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers=H())
    assert r.status_code == 200 and r.json()["result"]["tools"]
    node = brain.register(cloud, "node", "acc-node-mcp")
    assert edge.post("/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                     headers=brain.bearer(node["token"])).status_code in (401, 403)
