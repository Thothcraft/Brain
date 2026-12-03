import subprocess
import sys

import pytest

from lib.paths import APPS, CONTRACTS

pytestmark = [pytest.mark.req("OMI-N2"), pytest.mark.lane("static")]


def test_route_matrix_regenerates_identically_without_triage():
    if not (APPS / "desktop" / "macos").exists():
        pytest.skip("BLOCKED(env:THOTH_APPS_DIR)")
    out = subprocess.run([sys.executable, str(CONTRACTS / "omi-compat" / "gen_route_matrix.py"), str(APPS)],
                         capture_output=True, text=True, check=True).stdout
    assert "tier: triage" not in out
    assert out == (CONTRACTS / "omi-compat" / "route-matrix.yaml").read_text()
