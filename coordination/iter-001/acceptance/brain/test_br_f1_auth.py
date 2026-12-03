import pytest

pytestmark = [pytest.mark.req("BR-F1"), pytest.mark.lane("inproc")]


def test_authorize_returns_google_url(cloud):
    r = cloud.get("/v1/auth/authorize", follow_redirects=False)
    assert r.status_code in (200, 302, 307)
    url = r.headers.get("location") or r.json().get("url") or r.json().get("authorization_url", "")
    assert url.startswith("https://accounts.google.com/"), url


def test_password_login_gone(cloud):
    r = cloud.post("/api/token", data={"username": "acc-user-a", "password": "x"})
    assert r.status_code == 410, r.status_code


@pytest.mark.manual("MA-7")
@pytest.mark.lane("manual")
def test_google_round_trip_on_test_account():
    pytest.fail("run EXECUTION.md §BR-F1 with the MA-7 test account and record evidence")
