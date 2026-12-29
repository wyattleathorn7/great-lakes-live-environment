# Storage Policy

## Four storage classes

| Class | Location | Retention | Deletion rule |
|---|---|---|---|
| **Current live products** | GitHub Pages payload; one verified snapshot per product stream in Actions | Indefinite while current | Never deleted automatically |
| **Temporary publication artifacts** | Actions transport/product artifacts for an in-flight run | Until publication completes | Deleted only after a verified replacement |
| **Historical snapshots** | Old Actions artifacts, old Git versions | Zero by policy | Lightweight diagnostic first; full artifact only after verification |
| **Canonical recovery archives** | `recovery-evidence/` and the external recovery volume | Permanent | Never deleted by cleanup |

## Zero-retention rules (actively enforced)

- The default snapshot limits are zero successful and zero failed full snapshots.
- Only currently deployed products and artifacts needed by an active or incomplete publication are protected.
- GitHub Actions enforces a 1-day minimum retention on uploaded artifacts, so `scripts/zero_history_cleanup.py` actively deletes product snapshots and Pages transport artifacts immediately after verified publication (publisher mode), on failed/terminal runs (failed-run mode), and daily (sweep mode).
- Cleanup is idempotent, lease-protected, serialized with publishing, and fails closed when deployment-state has a pending/ambiguous intent, an owning run is nonterminal, or the artifact inventory is incomplete.
- Snapshot safety: a product/gradient snapshot (including Basin and Global coverage) is deleted only after a newer replacement is conclusively established for every directory it covers — deployed successfully, verified live by matching `metadata.json`/`current.png` SHA-256 against deployment-state, and with an equivalent coverage signature (`product`, `coverage_mode`, `crs`, `na_bounds`, `render_bounds`). The current live snapshot, a pending snapshot, an unverified replacement, and the only copy of any coverage are never deleted; when replacement cannot be established, the older snapshot is retained.
- Audit output is written to the workflow step summary and a local JSONL file; no retention-plan or audit artifacts are uploaded.
- Protected recovery archives live outside Actions (`recovery-evidence/` and the external recovery volume); new backups are not generated.

## Post-publication cleanup

Cleanup requires all of:

1. No pending or ambiguous publication.
2. Live-parity evidence marked successful.
3. Evidence manifest equal to the accepted deployment manifest.
4. Evidence transport artifact equal to the accepted transport artifact.
5. The replacement artifact present and readable.

A protected/current artifact is never deleted. An unverified artifact is never classified as obsolete from age alone.

## Git rules

`.gitignore` is not the enforcement. The pre-commit hook and CI inspect explicit staged and committed paths, accumulated blob versions, maximum blob size, and packed history:

- warning: 150 MiB
- hard ceiling: 250 MiB
- maximum single blob: 50 MiB
- exceptions require `authorized: true` and a reason

Run `scripts/install_git_hooks.sh` once per clone to configure `core.hooksPath`.

## Automatic exhaustion prevention (all storage layers)

`scripts/storage_monitor.py` (scheduled every six hours by
`.github/workflows/storage_monitor.yml`) measures every layer below against
operational thresholds far below platform quotas. On `critical` it first runs
the snapshot-safe sweep (`--max-deletes 500`), re-measures, and fails visibly
if the condition persists. Measurement failure also fails safely after the
same protective attempt. The monitor itself never deletes anything and never
sacrifices a live snapshot: deletion remains governed by the snapshot-safety
rule above.

| Layer | Prevention | Monitor thresholds (warn / critical) |
|---|---|---|
| Git commit history & objects | Generated products, `*.npy` caches and oversized blobs blocked by pre-commit + CI guards; CI fails above the 250 MiB packed ceiling | Repo size 1 GiB / 10 GiB |
| Actions artifacts (product snapshots & gradients) | `retention-days: 1` plus active deletion in publisher/failed-run/sweep modes | 20 GiB/40 GiB, 5k/10k count, stale (>48 h) 500/2000, generation 20 GiB/40 GiB per 24 h |
| Pages transport (`github-pages`) | Deleted after verified live parity in every publisher | 10 / 100 artifacts present |
| Actions caches | Only pip caching via `setup-python`; platform evicts LRU at 10 GiB/repo | 5 GiB / 8 GiB |
| Releases | No workflow creates releases or release assets | any bytes / 1 GiB |
| deployment-state ref | One small JSON blob per publication; reachable commit chain compacted to a single byte-identical orphan commit when ≥2,000 commits and no publication is pending (lease-protected) | 256 KiB/1 MiB blob, 2k/5k commits |
| Workflow run logs | Platform-managed with 90-day expiry (preserved; runs are never deleted to remove logs); no workflow uploads logs as artifacts. Monitor measures the complete rolling 90-day population via exact-day counts (no silent truncation at the API's 2,500 cap) and estimates retained log bytes from sampled per-workflow log zip sizes (GitHub exposes no aggregate log-storage API and no per-run log-size field, and log zips have no Content-Length, so sampled sizes are measured by capped download). At critical, optional diagnostic workflows are auto-disabled; essential product workflows are never disabled | Population 40k/80k per 90 d; estimated log bytes 10/25 GiB; rate 2k/5k per 24 h |
| Temporary files | Runner-local (`$RUNNER_TEMP`), deleted with the job; local intermediates git-ignored (`*.tmp`, `*.part`, `*.log`, `*.zip`) | n/a (ephemeral) |
| External recovery storage | Canonical archives are fixed local/SSD copies; no workflow generates new backups | n/a (not repository storage) |
