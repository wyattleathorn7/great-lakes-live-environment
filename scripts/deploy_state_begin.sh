#!/usr/bin/env bash
# Persist a deployment intent before Pages deployment.
#
# Required env: STATE_DIR, RUN_ID
# Optional: SITE, LEDGER, DEPLOYMENT_STATE_REF, COMMIT, JOB_NAME,
#           ALLOW_ROLLBACK, ROLLBACK_REASON, OPERATOR
set -euo pipefail

: "${STATE_DIR:?STATE_DIR required}"
: "${RUN_ID:?RUN_ID required}"
JOB_NAME="${JOB_NAME:-${GITHUB_JOB:-manual}}"
SITE="${SITE:-site}"
LEDGER="${LEDGER:-output/state/publish_ledger.json}"
REF="${DEPLOYMENT_STATE_REF:-deployment-state}"
COMMIT="${COMMIT:-$(git rev-parse HEAD)}"
STATE="$STATE_DIR/deployment_state.json"
SHA_FILE="$STATE_DIR/deployment_state.sha"
MARKER="$STATE_DIR/deployment_state.intent_pushed"

mkdir -p "$STATE_DIR"
rm -f "$MARKER"
python scripts/deployment_state_ref.py --ref "$REF" fetch \
  --out "$STATE" --sha-out "$SHA_FILE"

ARGS=(--site "$SITE" --ledger "$LEDGER" --run-id "$RUN_ID" \
      --commit "$COMMIT" --job "$JOB_NAME")
if [ -n "${PRODUCTS_FILE:-}" ]; then
  while IFS= read -r product; do
    [ -n "$product" ] && ARGS+=(--product "$product")
  done < "$PRODUCTS_FILE"
elif [ -n "${PRODUCTS:-}" ]; then
  IFS=, read -r -a PRODUCT_LIST <<< "$PRODUCTS"
  for product in "${PRODUCT_LIST[@]}"; do
    [ -n "$product" ] && ARGS+=(--product "$product")
  done
fi
if [ "${ALLOW_ROLLBACK:-false}" = "true" ]; then
  ARGS+=(--allow-rollback --reason "${ROLLBACK_REASON:-}" \
         --operator "${OPERATOR:-unknown}")
fi
python scripts/deployment_state.py --state "$STATE" begin "${ARGS[@]}"

python scripts/deployment_state_ref.py --ref "$REF" push \
  --file "$STATE" --expected-sha "$(cat "$SHA_FILE")" --sha-out "$SHA_FILE" \
  --message "deployment intent run=$RUN_ID job=$JOB_NAME commit=$COMMIT"
: > "$MARKER"
echo "deployment intent persisted for run $RUN_ID ($JOB_NAME)"
