import json
import time

import pytest

from lib import brain

pytestmark = [pytest.mark.req("OMI-F5"), pytest.mark.lane("inproc")]


def test_chat_streams_and_grounds_on_seeded_conversation(edge):
    h = brain.bearer(brain.user_token(1))
    edge.post("/v1/conversations/from-segments", headers=h, json={"source": "acceptance", "transcript_segments": [
        {"text": "The router password for the lab is stored with Priya.", "speaker": "SPEAKER_0",
         "is_user": True, "start": 0, "end": 3}]})
    t0, first, text = time.time(), None, ""
    with edge.stream("POST", "/v2/messages", headers=h, json={"text": "Who has the lab router password?"}) as r:
        assert r.status_code == 200 and "text/event-stream" in r.headers["content-type"]
        for line in r.iter_lines():
            if line.startswith("data:"):
                first = first or time.time() - t0
                text += line[5:]
    assert first is not None and first < 2.0, first
    assert "priya" in text.lower()


def test_chat_sessions_listed(edge):
    r = edge.get("/v2/chat-sessions", headers=brain.bearer(brain.user_token(1)))
    assert r.status_code == 200
