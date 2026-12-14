#!/usr/bin/env bash
# Record the outcome of a Pages deployment and advance durable lineage.
#
# Usage: deploy_state_finish.sh success|failed|ambiguous
# Required env: STATE_DIR, RUN_ID
# Optional: PAGE_URL, NOTE, DEPLOYMENT_STATE_REF
set -euo pipefail

MODE="${1:?mode required: success|failed|ambiguous}"
: "${STATE_DIR:?STATE_DIR required}"
: "${RUN_ID:?RUN_ID required}"
REF="${DEPLOYMENT_STATE_REF:-deployment-state}"
STATE="$STATE_DIR/deployment_state.json"
SHA_FILE="$STATE_DIR/deployment_state.sha"
MARKER="$STATE_DIR/deployment_state.intent_pushed"

# A failed deploy step is NOT proof that Pages did not accept the artifact.
# Only "the deploy step never ran" allows clearing the intent as failed.
if [ "$MODE" = "failed" ]; then
  case "${DEPLOY_STEP_OUTCOME:-}" in
    ""|skipped)
      : ;;
    *)
      MODE="ambiguous"
      NOTE="${NOTE:-deploy step outcome '${DEPLOY_STEP_OUTCOME}' cannot prove the Pages result; operator reconciliation required}"
      ;;
  esac
fi

if [ ! -f "$MARKER" ]; then
  if [ "$MODE" = "failed" ]; then
    echo "no persisted deployment intent; nothing to record"
    exit 0
  fi
  echo "FAIL: refusing to record '$MODE' without a persisted deployment intent" >&2
  exit 1
fi

if ! python - "$STATE" <<'PY'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("pending") else 1)
PY
then
  echo "no pending intent in local state; durable state is unchanged"
  rm -f "$MARKER"
  exit 0
fi

ARGS=(--status "$MODE" --run-id "$RUN_ID")
[ -n "${PAGE_URL:-}" ] && ARGS+=(--page-url "$PAGE_URL")
[ -n "${NOTE:-}" ] && ARGS+=(--note "$NOTE")
python scripts/deployment_state.py --state "$STATE" finish "${ARGS[@]}"

python scripts/deployment_state_ref.py --ref "$REF" push \
  --file "$STATE" --expected-sha "$(cat "$SHA_FILE")" --sha-out "$SHA_FILE" \
  --message "deployment result run=$RUN_ID status=$MODE"
rm -f "$MARKER"
echo "deployment result '$MODE' recorded for run $RUN_ID"
