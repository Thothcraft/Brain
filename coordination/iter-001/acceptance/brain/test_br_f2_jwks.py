import pytest
from jose import jwk, jwt

from lib import brain
from lib.contracts import schema, validate

pytestmark = [pytest.mark.req("BR-F2"), pytest.mark.lane("inproc")]


def _jwks(c):
    r = c.get("/v1/auth/jwks.json")
    assert r.status_code == 200, r.status_code
    return r.json()


def test_jwks_shape(cloud):
    keys = _jwks(cloud)
    validate(keys, schema("jwks"))
    assert any(k["kty"] == "RSA" and k["alg"] == "RS256" and k["use"] == "sig" for k in keys["keys"])


def _verify_offline(token, keys):
    kid = jwt.get_unverified_header(token).get("kid")
    key = next(k for k in keys["keys"] if k.get("kid") == kid)
    return jwt.decode(token, jwk.construct(key).to_dict(), algorithms=["RS256"],
                      options={"verify_aud": False})


def test_fresh_user_token_verifies_offline(cloud):
    tok = brain.user_token(1)
    assert jwt.get_unverified_header(tok)["alg"] == "RS256"
    assert _verify_offline(tok, _jwks(cloud))["sub"] == "1"


def test_node_token_verifies_offline(cloud):
    reg = brain.register(cloud, "node", "acc-node-jwks")
    claims = _verify_offline(reg["token"], _jwks(cloud))
    assert claims.get("kind", claims.get("scope")) in ("node", "node:mqtt", ["node"])


def test_legacy_hs256_still_accepted(edge):
    r = edge.get("/v1/users/profile", headers=brain.bearer(brain.legacy_hs256_token(1)))
    assert r.status_code == 200, r.status_code
