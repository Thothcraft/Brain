"""/v4/listen: Omi frame protocol on local STT. Audio fixture: OMI_LISTEN_WAV (16-bit mono PCM)."""
import json
import os
import time
import wave

import pytest

from lib import brain

pytestmark = [pytest.mark.req("OMI-F3"), pytest.mark.lane("inproc"), pytest.mark.needs_env("OMI_LISTEN_WAV")]


def _frames(path, ms=100):
    with wave.open(path) as w:
        rate, n = w.getframerate(), int(w.getframerate() * ms / 1000)
        while chunk := w.readframes(n):
            yield rate, chunk


def _stream(edge, extra=""):
    path = os.environ["OMI_LISTEN_WAV"]
    rate = next(_frames(path))[0]
    tok = brain.user_token(1)
    return edge.websocket_connect(f"/v4/listen?language=en&sample_rate={rate}&codec=pcm16&channels=1{extra}",
                                  headers=brain.bearer(tok)), path


def test_partial_segment_within_2s_and_final_text(edge):
    ws_ctx, path = _stream(edge)
    texts, first = [], None
    with ws_ctx as ws:
        t0 = time.time()
        for _, chunk in _frames(path):
            ws.send_bytes(chunk)
        ws.send_text(json.dumps({"type": "finalize"}))
        while True:
            msg = ws.receive_json()
            if isinstance(msg, list):
                first = first or time.time() - t0
                texts += [s["text"] for s in msg]
            elif msg.get("type") in ("conversation_created", "finalized", "memory_created"):
                break
        ws.close(code=1000)
    assert first is not None and first <= float(os.environ.get("OMI_PARTIAL_BUDGET_S", "2.0")) + len(texts) * 0
    expected = os.environ.get("OMI_LISTEN_EXPECT", "").lower().split()
    got = " ".join(texts).lower()
    hit = sum(w in got for w in expected) / max(len(expected), 1)
    assert hit >= float(os.environ.get("OMI_WORD_HIT_MIN", "0.7")), got


def test_close_1000_finalizes_conversation(edge):
    ws_ctx, path = _stream(edge)
    with ws_ctx as ws:
        for _, chunk in _frames(path):
            ws.send_bytes(chunk)
        ws.close(code=1000)
    time.sleep(2)
    convs = edge.get("/v1/conversations", headers=brain.bearer(brain.user_token(1))).json()
    assert any(c.get("status") in ("completed", "processing") for c in convs)


def test_segment_shape_matches_omi(edge):
    from omi.shapes import assert_shape
    ws_ctx, path = _stream(edge)
    with ws_ctx as ws:
        for _, chunk in _frames(path):
            ws.send_bytes(chunk)
        for _ in range(200):
            msg = ws.receive_json()
            if isinstance(msg, list) and msg:
                assert_shape("TranscriptSegment", msg[0])
                break
        ws.close(code=1001)


@pytest.mark.lane("live")
@pytest.mark.needs_env("NECKLACE_SYNC_FILE")
def test_offline_sync_upload_becomes_conversation(edge):
    with open(os.environ["NECKLACE_SYNC_FILE"], "rb") as f:
        r = edge.post("/v2/sync-local-files", files={"files": f}, headers=brain.bearer(brain.user_token(1)))
    assert r.status_code in (200, 202), r.status_code
