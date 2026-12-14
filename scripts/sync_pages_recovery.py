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
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class RefUpdateRejected(RuntimeError):
    """The API refused the update (non-fast-forward or validation error)."""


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


def api_update_ref(api_url, repo, token, sync_ref, target_sha, *,
                   max_attempts=3, sleep=time.sleep, timeout=30):
    """PATCH the ref with force=false; GitHub enforces fast-forward.

    No Git history is required, so a shallow checkout cannot cause a false
    rejection.  The request never asks for a forced update and never deletes
    the ref.
    """
    name = sync_ref.split("refs/heads/")[-1]
    url = f"{api_url.rstrip('/')}/repos/{repo}/git/refs/heads/{name}"
    body = json.dumps({"sha": target_sha, "force": False}).encode()
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "great-lakes-live-environment sync/1",
    }
    last_error = None
    for attempt in range(max_attempts):
        request = urllib.request.Request(url, data=body, method="PATCH",
                                         headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode())
            return (data.get("object") or {}).get("sha")
        except urllib.error.HTTPError as exc:
            message = exc.read().decode("utf-8", "replace")
            if exc.code in (409, 422):
                raise RefUpdateRejected(
                    f"HTTP {exc.code}: {message}") from exc
            if exc.code not in RETRYABLE_STATUS:
                raise RuntimeError(f"HTTP {exc.code}: {message}") from exc
            last_error = exc
            if attempt == max_attempts - 1:
                break
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = float(retry_after) if retry_after else 2 ** attempt
            except (TypeError, ValueError):
                delay = 2 ** attempt
            sleep(max(1.0, min(30.0, delay)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                break
            sleep(min(30.0, 2 ** attempt))
    raise last_error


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
        except RefUpdateRejected as exc:
            log(f"attempt {attempt}: API refused the update: {exc}")
            return 3
        except Exception as exc:  # noqa: BLE001 - concurrent update, retry
            log(f"attempt {attempt}: update rejected, re-evaluating: {exc}")
            continue
        try:
            after_target, after_sync = shas_fn(remote, target_ref, sync_ref)
        except Exception as exc:  # noqa: BLE001
            log(f"post-update verification could not read refs: {exc}")
            return 5
        log(f"updated: {sync_ref}={after_sync} (was {sync_sha}), "
            f"{target_ref}={after_target}")
        if after_sync == target_sha:
            return 0
        try:
            later = relation_fn(target_sha, after_sync)
        except Exception:  # noqa: BLE001
            later = None
        if later == "ahead":
            log("pages-recovery advanced to a later fast-forward; accepted")
            return 0
        log("post-update verification failed: unexpected pages-recovery state")
        return 5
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
    parser.add_argument("--update", choices=("git", "api"), default="git")
    parser.add_argument("--api-url", default=os.environ.get(
        "GITHUB_API_URL", "https://api.github.com"))
    parser.add_argument("--token-env", default="GITHUB_TOKEN")
    args = parser.parse_args(argv)

    if args.ancestry == "api":
        relation = lambda sync_sha, target_sha: api_relation(  # noqa: E731
            args.repo, sync_sha, target_sha)
    else:
        relation = local_relation
    push_fn = None
    if args.update == "api":
        token = os.environ.get(args.token_env, "")
        if not args.repo or not token:
            print("FAIL: --repo and token are required for --update api",
                  file=sys.stderr)
            return 2
        push_fn = lambda sha: api_update_ref(  # noqa: E731
            args.api_url, args.repo, token, args.sync_ref, sha)
    return sync(args.remote, args.target_ref, args.sync_ref, relation,
                push_fn=push_fn, max_attempts=args.max_attempts)


if __name__ == "__main__":
    sys.exit(main())
