import pytest

from lib import brain
from lib.contracts import schema, validate

pytestmark = [pytest.mark.req("BR-N7"), pytest.mark.lane("inproc")]


def _flat(routes, prefix=""):
    out = set()
    for r in routes:
        if hasattr(r, "original_router"):  # FastAPI>=0.16x lazy include
            out |= _flat(r.original_router.routes, prefix + (getattr(r.include_context, "prefix", "") or ""))
        elif getattr(r, "path", None) is not None:
            out.add(prefix + r.path)
    return out


def _h():
    return brain.bearer(brain.user_token(1))


@pytest.mark.parametrize("profile", ["cloud", "edge", "full"])
def test_health_reports_profile(profile):
    with brain.client(profile) as c:
        body = c.get("/health").json()
        validate(body, schema("health"))
        assert body["profile"] == profile


def test_cloud_hides_edge_domains(cloud):
    from brain.test_br_f1_auth import AUTHZ
    assert cloud.get("/v1/context/evidence", headers=_h()).status_code in (404, 405)
    assert cloud.get("/api/file/list", headers=_h()).status_code in (404, 405)
    assert cloud.get("/v1/auth/authorize", params=AUTHZ, follow_redirects=False).status_code in (200, 302, 307)


def test_edge_serves_context_and_auth_metadata(edge):
    assert edge.get("/v1/context/evidence", headers=_h()).status_code != 404
    assert edge.get("/v1/auth/jwks.json").status_code in (200, 404)  # edge may proxy/cache JWKS


def test_full_is_superset(full, cloud, edge):
    paths = lambda c: _flat(c.app.routes)
    assert paths(cloud) <= paths(full) and paths(edge) <= paths(full)


def test_cloud_and_edge_differ(cloud, edge):
    paths = lambda c: _flat(c.app.routes)
    assert paths(cloud) != paths(edge)
