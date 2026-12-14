#!/usr/bin/env python3
"""Advance pages-recovery to main by fast-forward only.

Safety rules:
* never force, reset, delete or recreate a ref;
* re-read both remote refs immediately before the update;
* refuse unless the current pages-recovery commit is an ancestor of the
  intended main commit (checked through the GitHub compare API or, for local
  test repositories, with ``git merge-base --is-ancestor``);
* if main advances during the run, re-evaluate against the newer commit
  instead of pushing an older one;
* never touch main and never deploy Pages.

Exit codes: 0 = synchronized/already, 2 = invalid refs or read failure,
3 = refused (not a fast-forward), 4 = push rejected / attempts exhausted.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def git(*args, check=True):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def remote_shas(remote, target_ref, sync_ref):
    """Return (target_sha, sync_sha) read fresh from the remote."""
    output = git("ls-remote", remote, target_ref, sync_ref).stdout
    found = {}
    for line in output.splitlines():
        sha, name = line.split("\t", 1)
        found[name] = sha
    return found.get(target_ref), found.get(sync_ref)


def api_relation(repo, sync_sha, target_sha):
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/compare/{sync_sha}...{target_sha}",
         "--jq", ".status"], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def local_relation(sync_sha, target_sha):
    if git("merge-base", "--is-ancestor", sync_sha, target_sha,
           check=False).returncode == 0:
        return "ahead"
    if git("merge-base", "--is-ancestor", target_sha, sync_sha,
           check=False).returncode == 0:
        return "behind"
    return "diverged"


def decide(target_sha, sync_sha, relation):
    if not target_sha or not sync_sha:
        return "invalid", "missing remote ref"
    if target_sha == sync_sha:
        return "already", "refs identical"
    if relation in ("ahead", "identical"):
        return "fast-forward", f"{sync_sha} -> {target_sha}"
    return "refuse", f"{relation}: {sync_sha} is not an ancestor of {target_sha}"


def sync(remote, target_ref, sync_ref, relation_fn, *, shas_fn=remote_shas,
         push_fn=None, max_attempts=3, log=print):
    def push(target_sha):
        if push_fn is not None:
            return push_fn(target_sha)
        if git("cat-file", "-e", f"{target_sha}^{{commit}}",
               check=False).returncode != 0:
            git("fetch", "--quiet", "--depth=1", remote, target_ref)
        result = git("push", "--quiet", remote, f"{target_sha}:{sync_ref}",
                     check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "push rejected")
        return True

    for attempt in range(1, max_attempts + 1):
        try:
            target_sha, sync_sha = shas_fn(remote, target_ref, sync_ref)
        except Exception as exc:  # noqa: BLE001 - cannot verify means stop
            log(f"attempt {attempt}: cannot read remote refs: {exc}")
            return 2
        try:
            relation = (relation_fn(sync_sha, target_sha)
                        if target_sha and sync_sha else None)
        except Exception as exc:  # noqa: BLE001 - ancestry unverifiable
            log(f"attempt {attempt}: cannot determine ancestry: {exc}")
            return 2
        decision, reason = decide(target_sha, sync_sha, relation)
        log(f"attempt {attempt}: target={target_sha} sync={sync_sha} "
            f"relation={relation} decision={decision} ({reason})")
        if decision == "already":
            return 0
        if decision == "invalid":
            return 2
        if decision == "refuse":
            return 3
        try:
            latest = shas_fn(remote, target_ref, sync_ref)
        except Exception as exc:  # noqa: BLE001 - cannot verify means stop
            log(f"attempt {attempt}: cannot re-read remote refs: {exc}")
            return 2
        if latest != (target_sha, sync_sha):
            log(f"attempt {attempt}: refs changed before update "
                f"(now {latest}); re-evaluating")
            continue
        try:
            push(target_sha)
        except Exception as exc:  # noqa: BLE001 - concurrent update, retry
            log(f"attempt {attempt}: push rejected, re-evaluating: {exc}")
            continue
        log(f"fast-forwarded {sync_ref} to {target_sha}")
        return 0
    log("attempts exhausted; no update performed")
    return 4


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--target-ref", default="refs/heads/main")
    parser.add_argument("--sync-ref", default="refs/heads/pages-recovery")
    parser.add_argument("--ancestry", choices=("api", "local"), default="api")
    parser.add_argument("--repo", default="")
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args(argv)

    if args.ancestry == "api":
        relation = lambda sync_sha, target_sha: api_relation(  # noqa: E731
            args.repo, sync_sha, target_sha)
    else:
        relation = local_relation
    return sync(args.remote, args.target_ref, args.sync_ref, relation,
                max_attempts=args.max_attempts)


if __name__ == "__main__":
    sys.exit(main())
