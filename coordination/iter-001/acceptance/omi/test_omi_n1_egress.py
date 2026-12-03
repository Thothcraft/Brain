import os
import subprocess
import sys

import pytest

from lib.paths import BRAIN

pytestmark = [pytest.mark.req("OMI-N1")]
FORBIDDEN = ("firebase_admin", "google.cloud.firestore", "pinecone", "typesense", "openai")


@pytest.mark.lane("static")
def test_edge_profile_imports_no_cloud_sdks():
    code = ("import os,sys;os.environ['BRAIN_PROFILE']='edge';sys.path.insert(0,'.');"
            "import server.main as m;m.create_app(profile='edge');"
            f"bad=[k for k in sys.modules if k.split('.')[0] in {[f.split('.')[0] for f in FORBIDDEN]!r} "
            f"and any(k==f or k.startswith(f+'.') for f in {FORBIDDEN!r})];print(','.join(bad))")
    env = dict(os.environ, DATABASE_URL="sqlite://", SECRET_KEY="acc")
    r = subprocess.run([sys.executable, "-c", code], cwd=BRAIN, env=env, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1:] in ([], [""]), r.stdout


@pytest.mark.lane("live")
@pytest.mark.manual("MA-11")
def test_s2_suite_passes_in_egress_denied_netns():
    pytest.fail("run EXECUTION.md §OMI-N1 (netns lane) and attach the capture")
