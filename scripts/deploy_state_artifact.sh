#!/usr/bin/env bash
# Bind the uploaded Pages artifact identity to the pending deployment intent.
#
# Required env: STATE_DIR, ARTIFACT_ID, ARTIFACT_NAME, RUN_ID
# Optional: COMMIT (default: current checkout HEAD), JOB_NAME,
#           DEPLOYMENT_STATE_REF
set -euo pipefail

: "${STATE_DIR:?STATE_DIR required}"
: "${ARTIFACT_ID:?ARTIFACT_ID required (upload-pages-artifact output)}"
: "${ARTIFACT_NAME:?ARTIFACT_NAME required}"
: "${RUN_ID:?RUN_ID required}"
JOB_NAME="${JOB_NAME:-${GITHUB_JOB:-manual}}"
COMMIT="${COMMIT:-$(git rev-parse HEAD)}"
RUN_HEAD_SHA="${RUN_HEAD_SHA:-${GITHUB_SHA:-}}"
REPOSITORY_ID="${REPOSITORY_ID:-${GITHUB_REPOSITORY_ID:-}}"
REF="${DEPLOYMENT_STATE_REF:-deployment-state}"
STATE="$STATE_DIR/deployment_state.json"
SHA_FILE="$STATE_DIR/deployment_state.sha"
IDENTITY="$STATE_DIR/artifact_identity.json"

: "${RUN_HEAD_SHA:?RUN_HEAD_SHA required (workflow dispatch SHA)}"
: "${REPOSITORY_ID:?REPOSITORY_ID required}"

if [ ! -f "$STATE" ]; then
  echo "FAIL: no local deployment state" >&2
  exit 1
fi

python scripts/artifact_identity.py fetch \
  --artifact-id "$ARTIFACT_ID" \
  --name "$ARTIFACT_NAME" \
  --run-id "$RUN_ID" \
  --run-head-sha "$RUN_HEAD_SHA" \
  --source-commit-sha "$COMMIT" \
  --repository-id "$REPOSITORY_ID" \
  --out "$IDENTITY"

python scripts/deployment_state.py --state "$STATE" attach-artifact \
  --artifact-json "$IDENTITY" --run-id "$RUN_ID" --job "$JOB_NAME"

python scripts/deployment_state_ref.py --ref "$REF" push \
  --file "$STATE" --expected-sha "$(cat "$SHA_FILE")" --sha-out "$SHA_FILE" \
  --message "artifact identity run=$RUN_ID job=$JOB_NAME"
