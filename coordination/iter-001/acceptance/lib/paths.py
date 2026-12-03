"""Repo/contract locations. Every path is overridable by env (EXECUTION.md)."""
import os
from pathlib import Path

ACCEPTANCE = Path(__file__).resolve().parents[1]
CONTRACTS = ACCEPTANCE / "fixtures" / "contracts"
TEAM_ROOT = Path(os.environ.get("THOTH_TEAM_ROOT", "/home/gad/Desktop/thothcraft"))


def repo(name: str) -> Path:
    env = "THOTH_" + name.upper().replace("THOTHCRAFT-", "").replace("-", "_") + "_DIR"
    return Path(os.environ.get(env, TEAM_ROOT / name))


BRAIN = repo("thothcraft-brain")
IOT = repo("thothcraft-iot")
WHISPY = repo("whispy")
APPS = repo("thothcraft-apps")
