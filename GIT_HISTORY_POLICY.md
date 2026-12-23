# Git History Policy

## Permanent rule

- The current working project is the authoritative version.
- Historical generated environmental products are **not retained** in Git.
- The repository must **not accumulate generated site, KML, raster, or publication-state payloads**.
- Future source changes preserve normal useful development history without committing generated environmental outputs.

## What counts as generated publication content

- `site/` product directories and `site/kml/`
- `kml/`
- `output/` state, ledgers, and generated arrays
- `deployment_state.json` publication state

The static site shell (`site/index.html`, `site/.nojekyll`) has no generator and must be
migrated to a source location such as `seed/site-shell/` before history replacement.

## Required workflow

1. Run `scripts/git_history_maintenance.py plan` (dry-run).
2. Run `scripts/git_history_maintenance.py prepare --out <scratch>`.
3. Run `scripts/git_history_maintenance.py verify --fresh <scratch>`.
4. Review the reported old and proposed sizes and the state file.
5. Remote replacement requires **both** `--authorize-replace` and `--confirm-replace`.
6. A replacement is attempted only once per prepared history. Do not retry against a
   repository quota rejection; wait for quota resolution and resume with `status`.

## Commit guard

`scripts/git_generated_guard.py` rejects any staged generated path. Publishing must
deliver generated products through artifacts or durable publication storage, never
through Git commits.

## Scope

This policy covers Git history. GitHub Actions artifact retention is a separate storage
policy.
