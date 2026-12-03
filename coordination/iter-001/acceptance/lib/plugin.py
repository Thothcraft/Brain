"""BLOCKED gating + per-requirement report. A BLOCKED test is never a pass."""
import json
import os
import time
from collections import defaultdict

import pytest

from lib.paths import ACCEPTANCE

PROD_HOSTS = ("api.thothcraft.com", "thothcraft.com/api", "api.omi.me", "omiapi.com")
URL_ENVS = ("EDGE_URL", "CLOUD_URL", "RELAY_URL", "MQTT_URL")


def pytest_configure(config):
    for env in URL_ENVS:
        val = os.environ.get(env, "")
        if any(h in val for h in PROD_HOSTS):
            pytest.exit(f"{env}={val} points at production; acceptance never touches prod", 2)


def _blocked(reason):
    pytest.skip(f"BLOCKED({reason})")


def pytest_runtest_setup(item):
    for m in item.iter_markers("hardware"):
        name = m.args[0]
        if os.environ.get("THOTH_HW_" + name.upper().replace("-", "_")) != "1":
            _blocked(f"hardware:{name}")
    for m in item.iter_markers("manual"):
        mid = m.args[0]
        if os.environ.get("THOTH_MANUAL_" + mid.upper().replace("-", "_")) != "done":
            _blocked(f"manual:{mid}")
    for m in item.iter_markers("needs_env"):
        for name in m.args:
            if not os.environ.get(name):
                _blocked(f"env:{name}")


_results = defaultdict(list)


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        reqs = getattr(report, "_reqs", None) or []
        if report.skipped:
            msg = str(report.longrepr[-1]) if isinstance(report.longrepr, tuple) else str(report.longrepr)
            status = "blocked" if "BLOCKED(" in msg else "skipped"
        else:
            status = report.outcome
        for r in reqs:
            _results[r].append({"test": report.nodeid, "status": status})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    rep._reqs = [a for m in item.iter_markers("req") for a in m.args]


def pytest_terminal_summary(terminalreporter):
    if not _results:
        return
    summary = {}
    for req, rows in sorted(_results.items()):
        sts = {r["status"] for r in rows}
        summary[req] = ("failed" if "failed" in sts else "blocked" if "blocked" in sts
                        else "skipped" if "skipped" in sts else "passed")
    out = ACCEPTANCE / "results" / f"run-{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "tests": _results}, indent=2))
    terminalreporter.write_sep("=", "requirement status")
    for req, st in summary.items():
        terminalreporter.write_line(f"{req:10s} {st}")
    terminalreporter.write_line(f"report: {out}")
