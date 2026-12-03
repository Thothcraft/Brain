import json

import jsonschema
import pytest

from lib.paths import WHISPY

pytestmark = [pytest.mark.req("WSP-F1a"), pytest.mark.lane("contract")]
SUBJECTS = ["occupancy.v1", "radar.features.v1", "csi.frame.v1", "radio.ble.v1", "audio.level.v1",
            "imu.window.v1", "actuator.status.v1"]


def _schema():
    p = WHISPY / "contracts" / "schemas" / "mqtt-envelope.schema.json"
    assert p.exists(), f"missing {p}"
    return json.loads(p.read_text())


def test_envelope_schema_published():
    s = _schema()
    assert {"v", "ts", "node_id", "subject", "data"} <= set(s.get("required", []))


@pytest.mark.parametrize("subject", SUBJECTS)
def test_fixture_per_subject_validates(subject):
    p = WHISPY / "contracts" / "fixtures" / "mqtt" / f"{subject}.json"
    assert p.exists(), f"missing fixture {p}"
    jsonschema.Draft202012Validator(_schema()).validate(json.loads(p.read_text()))


def test_whispy_tests_cover_fixtures():
    tests = "".join(p.read_text() for p in (WHISPY / "packages" / "whispy" / "tests").glob("test_*.py"))
    assert "mqtt-envelope" in tests
