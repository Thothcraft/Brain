import pytest

from lib import brain
from omi.shapes import assert_shape

pytestmark = [pytest.mark.req("OMI-F4"), pytest.mark.lane("inproc")]
SEGMENTS = [{"text": "Remind me to send the lab report to Dr. Lee by Friday.", "speaker": "SPEAKER_0",
             "is_user": True, "start": 0.0, "end": 3.2},
            {"text": "Also I prefer oat milk in my coffee.", "speaker": "SPEAKER_0", "is_user": True,
             "start": 3.4, "end": 5.6}]


@pytest.fixture(scope="module")
def conv(edge):
    r = edge.post("/v1/conversations/from-segments", json={"transcript_segments": SEGMENTS, "source": "acceptance"},
                  headers=brain.bearer(brain.user_token(1)))
    assert r.status_code in (200, 201), r.status_code
    return r.json()


def test_finalized_conversation_has_structure(conv):
    c = conv.get("conversation", conv)
    assert_shape("Conversation", c)
    s = c["structured"]
    assert s.get("title") and s.get("overview")
    assert any("report" in (a.get("description", "")).lower() for a in s.get("action_items", []))


def test_memory_proposed_as_typed_change(edge, conv):
    r = edge.get("/v1/review/changes", headers=brain.bearer(brain.user_token(1)))
    assert r.status_code == 200
    assert "oat milk" in r.text.lower()


@pytest.mark.parametrize("path,cls", [("/v1/conversations", "Conversation"), ("/v3/memories", "MemoryDB")])
def test_list_shapes(edge, conv, path, cls):
    items = edge.get(path, headers=brain.bearer(brain.user_token(1))).json()
    assert items, path
    assert_shape(cls, items[0])


def test_action_items_listed(edge, conv):
    r = edge.get("/v1/action-items", headers=brain.bearer(brain.user_token(1)))
    assert r.status_code == 200 and "report" in r.text.lower()
