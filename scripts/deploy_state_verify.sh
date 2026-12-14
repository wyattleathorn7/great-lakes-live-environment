#!/usr/bin/env bash
# Re-verify the deployment payload after the Pages artifact was staged and
# immediately before deployment.  If any file changed since the intent was
# persisted, the payload manifest no longer describes the uploaded artifact
# and deployment must not proceed.
#
# Required env: STATE_DIR
# Optional: SITE, DEPLOYMENT_STATE_REF
set -euo pipefail

: "${STATE_DIR:?STATE_DIR required}"
SITE="${SITE:-site}"
STATE="$STATE_DIR/deployment_state.json"

if [ ! -f "$STATE" ]; then
  echo "FAIL: no local deployment state to verify" >&2
  exit 1
fi
python scripts/deployment_state.py --state "$STATE" verify --site "$SITE"
