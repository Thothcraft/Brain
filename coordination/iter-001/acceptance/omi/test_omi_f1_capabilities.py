import pytest

from lib import brain
from lib.contracts import families, omi_schema, route_matrix, validate

pytestmark = [pytest.mark.req("OMI-F1"), pytest.mark.lane("inproc")]


def _caps(c):
    r = c.get("/v1/edge/capabilities", headers=brain.bearer(brain.user_token(1)))
    assert r.status_code == 200, r.status_code
    return r.json()


def test_capabilities_schema(edge):
    import jsonschema
    jsonschema.Draft202012Validator(omi_schema("capabilities")).validate(_caps(edge))


def test_every_matrix_family_listed(edge):
    caps = _caps(edge)["families"]
    missing = [r["family"] for r in route_matrix() if r["family"] not in caps]
    assert not missing, missing


@pytest.mark.parametrize("family", families("not_supported"))
def test_not_supported_is_501_never_200(edge, family):
    r = edge.get(family + "/acceptance-probe", headers=brain.bearer(brain.user_token(1)))
    assert r.status_code == 501, (family, r.status_code)
    assert r.json().get("code") == "not_supported"


def test_not_supported_state_matches(edge):
    caps = _caps(edge)["families"]
    for fam in families("not_supported"):
        assert caps[fam]["state"] == "not_supported", fam
