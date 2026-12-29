#!/usr/bin/env python3
"""Compact the deployment-state ref history without changing its content.

Every publication advances deployment-state by one commit, so reachable
history grows indefinitely even though the JSON payload is capped. This
script replaces the chain with a single orphan commit containing the
byte-identical current ``deployment_state.json``.

Safety (all fail closed):
  * Refuses while the state has a pending/ambiguous publication intent.
  * No-ops below the commit-count threshold.
  * Pushes with ``--force-with-lease`` bound to the exact ref SHA read, so a
    publisher racing the compaction wins and compaction simply retries on
    the next cycle instead of losing the concurrent advance.
  * Verifies afterwards that the ref is a single commit whose blob is
    byte-identical to the pre-compaction blob.

Exit codes: 0 = compacted or no-op, 3 = refused (pending or lease race;
retry next cycle), 1 = error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

DEFAULT_REF = "deployment-state"
FILENAME = "deployment_state.json"
DEFAULT_THRESHOLD = 2000
BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


def should_compact(commit_count, pending, threshold=DEFAULT_THRESHOLD):
    if pending:
        return False, "pending publication intent present"
    if commit_count < threshold:
        return False, f"commit count {commit_count} below threshold {threshold}"
    return True, f"commit count {commit_count} at or above threshold {threshold}"


def git(*args, input_text=None, env=None, check=True):
    result = subprocess.run(["git", *args], capture_output=True,
                            text=True, input=input_text,
                            env={**__import__("os").environ, **(env or {})})
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def fetch_history(remote, ref):
    git("fetch", "-q", "--filter=blob:none", remote, f"refs/heads/{ref}")
    count = int(git("rev-list", "--count", "FETCH_HEAD").stdout.strip())
    tip = git("rev-parse", "FETCH_HEAD").stdout.strip()
    return tip, count


def fetch_tip_blob(remote, ref):
    git("fetch", "-q", "--depth=1", remote, f"refs/heads/{ref}")
    tip = git("rev-parse", "FETCH_HEAD").stdout.strip()
    blob_sha = git("rev-parse", f"{tip}:{FILENAME}").stdout.strip()
    content = git("show", f"{tip}:{FILENAME}").stdout
    return tip, blob_sha, content


def build_orphan(content, message):
    proc = subprocess.run(["git", "hash-object", "-w", "--stdin"],
                          input=content, capture_output=True,
                          text=True, check=True)
    blob = proc.stdout.strip()
    tree = git("mktree",
               input_text=f"100644 blob {blob}\t{FILENAME}\n").stdout.strip()
    env = {"GIT_AUTHOR_NAME": BOT_NAME, "GIT_AUTHOR_EMAIL": BOT_EMAIL,
           "GIT_COMMITTER_NAME": BOT_NAME, "GIT_COMMITTER_EMAIL": BOT_EMAIL}
    commit = git("commit-tree", tree, "-m", message, env=env).stdout.strip()
    return commit, blob


def compact(remote, ref=DEFAULT_REF, threshold=DEFAULT_THRESHOLD):
    """Return (status, detail). status: compacted|noop|refused."""
    tip, count = fetch_history(remote, ref)
    tip2, blob_sha, content = fetch_tip_blob(remote, ref)
    if tip != tip2:
        return "refused", f"deployment-state moved during inspection ({tip} -> {tip2})"
    try:
        state = json.loads(content)
    except ValueError as exc:
        return "refused", f"unparseable deployment state: {exc}"
    ok, reason = should_compact(count, state.get("pending"), threshold)
    if not ok:
        status = "refused" if state.get("pending") else "noop"
        return status, reason
    commit, new_blob = build_orphan(
        content,
        f"Compact deployment-state history (revision {state.get('revision')})")
    if new_blob != blob_sha:
        return "refused", "rebuilt blob differs from current blob; refusing to push"
    push = git("push", f"--force-with-lease=refs/heads/{ref}:{tip}",
               remote, f"{commit}:refs/heads/{ref}", check=False)
    if push.returncode != 0:
        return "refused", (f"lease push rejected (concurrent advance?): "
                           f"{push.stderr.strip()[:200]}")
    tip3, count3 = fetch_history(remote, ref)
    if count3 != 1 or tip3 != commit:
        return "refused", f"post-compaction verification failed (count={count3})"
    return "compacted", f"{count} commits -> 1 (revision {state.get('revision')})"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--ref", default=DEFAULT_REF)
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)
    try:
        status, detail = compact(args.remote, args.ref, args.threshold)
    except (RuntimeError, ValueError) as exc:
        print(f"FAIL: deployment-state compaction error: {exc}", file=sys.stderr)
        return 1
    print(f"deployment-state compaction: {status}: {detail}")
    return 3 if status == "refused" else 0


if __name__ == "__main__":
    sys.exit(main())
