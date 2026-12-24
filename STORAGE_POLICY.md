# Storage Policy

## Four storage classes

| Class | Location | Retention | Deletion rule |
|---|---|---|---|
| **Current live products** | GitHub Pages payload; one verified snapshot per product stream in Actions | Indefinite while current | Never deleted automatically |
| **Temporary publication artifacts** | Actions transport/product artifacts for an in-flight run | Until publication completes | Deleted only after a verified replacement |
| **Historical snapshots** | Old Actions artifacts, old Git versions | Zero by policy | Lightweight diagnostic first; full artifact only after verification |
| **Canonical recovery archives** | `recovery-evidence/` and the external recovery volume | Permanent | Never deleted by cleanup |

## Zero-retention rules

- The default snapshot limits are zero successful and zero failed full snapshots.
- Only the current last-known-good product survives.
- Failed snapshots become lightweight JSONL diagnostics.
- Pinning a full snapshot is rejected; protected recovery assets belong outside Actions.
- Unknown materiality blocks pruning.
- The Actions platform minimum retention is one day; true zero requires post-publication deletion after verified replacement.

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
