import re

import pytest

from lib.paths import APPS

pytestmark = [pytest.mark.req("OMI-F6")]
OMI_HOSTS = re.compile(r"(api\.omi\.me|omiapi\.com|h\.omi\.me|based-hardware)")


@pytest.mark.lane("static")
def test_thoth_macos_build_config_has_no_omi_cloud_defaults():
    env = APPS / "desktop" / "macos" / "Desktop" / "Sources" / "DesktopBackendEnvironment.swift"
    if not env.exists():
        pytest.skip("BLOCKED(env:THOTH_APPS_DIR)")
    src = env.read_text()
    assert "thoth" in src.lower(), "no thoth build branch in DesktopBackendEnvironment"
    thoth = src[src.lower().index("thoth"):]
    assert not OMI_HOSTS.search(thoth.split("\n\n")[0]), "thoth branch still resolves to Omi cloud"


@pytest.mark.lane("manual")
@pytest.mark.hardware("macbook")
@pytest.mark.manual("MA-10")
def test_s2_flow_on_macbook_with_zero_omi_requests():
    pytest.fail("run EXECUTION.md §OMI-F6 on the MacBook; attach recording + network capture")
