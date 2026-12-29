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
