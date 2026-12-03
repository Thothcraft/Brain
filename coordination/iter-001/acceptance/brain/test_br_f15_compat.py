import os
import subprocess
import sys

import pytest

from lib.paths import BRAIN

pytestmark = [pytest.mark.req("BR-F15"), pytest.mark.lane("inproc")]


def test_existing_app_compat_suite_green_under_edge():
    env = dict(os.environ, BRAIN_PROFILE="edge")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_app_compat.py"],
                       cwd=BRAIN, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:]


@pytest.mark.parametrize("path", ["/v1/conversations", "/v3/memories", "/v1/action-items", "/v1/users/profile"])
def test_compat_routes_mounted_on_edge(edge, path):
    from lib import brain
    assert edge.get(path, headers=brain.bearer(brain.user_token(1))).status_code == 200
