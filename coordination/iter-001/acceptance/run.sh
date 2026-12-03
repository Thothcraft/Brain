#!/usr/bin/env bash
# Usage: acceptance/run.sh [pytest args]. Repo dirs default to $THOTH_TEAM_ROOT/<repo> (EXECUTION.md).
set -euo pipefail
cd "$(dirname "$0")"
BRAIN="${THOTH_BRAIN_DIR:-${THOTH_TEAM_ROOT:-/home/gad/Desktop/thothcraft}/thothcraft-brain}"
exec uv run --python 3.12 --with-requirements "$BRAIN/requirements.txt" --with-requirements requirements.txt \
  python -m pytest -p no:cacheprovider "$@"
