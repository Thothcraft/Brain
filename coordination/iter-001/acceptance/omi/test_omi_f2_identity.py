import pytest

from lib import brain

pytestmark = [pytest.mark.req("OMI-F2"), pytest.mark.lane("inproc")]
S2_IDENTITY = ["/v1/users/profile", "/v1/users/language", "/v1/users/people", "/v1/users/available-languages"]


@pytest.mark.parametrize("path", S2_IDENTITY)
def test_identity_family_served_natively(edge, path):
    r = edge.get(path, headers=brain.bearer(brain.user_token(1)))
    assert r.status_code == 200, (path, r.status_code)


def test_capabilities_mark_users_native(edge):
    caps = edge.get("/v1/edge/capabilities", headers=brain.bearer(brain.user_token(1))).json()
    assert caps["families"]["/v1/users"]["state"] == "native"
