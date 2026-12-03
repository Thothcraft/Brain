import pytest

pytestmark = [pytest.mark.req("BR-F1"), pytest.mark.lane("inproc")]
AUTHZ = {"provider": "google", "redirect_uri": "http://127.0.0.1:53682/callback", "state": "acc-state",
         "code_challenge": "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM", "code_challenge_method": "S256"}


def test_authorize_returns_google_url(cloud):
    r = cloud.get("/v1/auth/authorize", params=AUTHZ, follow_redirects=False)
    assert r.status_code in (200, 302, 307)
    url = r.headers.get("location") or r.json().get("url") or r.json().get("authorization_url", "")
    assert url.startswith("https://accounts.google.com/"), url


def test_password_login_gone(cloud):
    r = cloud.post("/api/token", json={"username": "acc-user-a", "password": "x"})
    assert r.status_code == 410, r.status_code


@pytest.mark.manual("MA-7")
@pytest.mark.lane("manual")
def test_google_round_trip_on_test_account():
    pytest.fail("run EXECUTION.md §BR-F1 with the MA-7 test account and record evidence")
