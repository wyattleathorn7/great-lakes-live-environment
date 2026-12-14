#!/usr/bin/env bash
# Freeze the validated site into an immutable staging directory.
#
# After this step nothing writes to STAGE_DIR again; the payload manifest,
# the uploaded Pages artifact and the deployment all refer to these exact
# bytes.
#
# Required env: STAGE_DIR
# Optional: SITE (default: site)
set -euo pipefail

: "${STAGE_DIR:?STAGE_DIR required}"
SITE="${SITE:-site}"

if [ ! -d "$SITE" ]; then
  echo "FAIL: source site directory missing: $SITE" >&2
  exit 1
fi

python - "$SITE" "$STAGE_DIR" <<'PY'
import shutil
import sys
from pathlib import Path

site = Path(sys.argv[1]).resolve()
stage = Path(sys.argv[2]).resolve()
if stage == Path("/") or len(stage.parts) < 3:
    raise SystemExit(f"refusing unsafe staging directory: {stage}")
repo = Path.cwd().resolve()
if stage == repo or repo in stage.parents:
    raise SystemExit(f"refusing staging directory inside the repository: {stage}")
if stage == site or site in stage.parents or stage in site.parents:
    raise SystemExit(f"refusing staging directory overlapping the site: {stage}")
if stage.exists():
    shutil.rmtree(stage)
shutil.copytree(site, stage, symlinks=True)
count = sum(1 for path in stage.rglob("*") if path.is_file())
print(f"staged {count} files from {site} -> {stage}")
PY
