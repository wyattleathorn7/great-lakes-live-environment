#!/usr/bin/env python3
"""Hand off a persisted payload to the deployment-only workflow.

Dispatches ``deploy_pages_only.yml`` on ``pages-recovery`` with the exact
persisted content SHA, but only when the deployment state shows that new
content actually needs deploying, and only when no deployment for the same
target is already queued or running.  It never modifies refs and never
deploys anything itself.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
WORKFLOW = "deploy_pages_only.yml"
COMPARE_KEYS = ("source_version", "version_epoch", "processing_epoch",
                "metadata_sha256", "current_png_sha256", "legend_png_sha256")


class DispatchError(RuntimeError):
    """The handoff could not be completed."""


def payload_changed(products, state):
    """True when at least one persisted product differs from deployed state."""
    deployed = state.get("deployed") or {}
    for directory, candidate in products.items():
        old = deployed.get(directory)
        if old is None:
            return True
        if any(old.get(key) != candidate.get(key) for key in COMPARE_KEYS):
            return True
    return False


def _request(url, token, *, method="GET", body=None, timeout=30,
             max_attempts=3, sleep=time.sleep):
    headers = {"Authorization": f"Bearer {token}",
               "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": "great-lakes-live-environment handoff/1"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    last_error = None
    for attempt in range(max_attempts):
        request = urllib.request.Request(url, data=data, method=method,
                                         headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                return response.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as exc:
            message = exc.read().decode("utf-8", "replace")[:300]
            if exc.code not in RETRYABLE_STATUS:
                raise DispatchError(f"HTTP {exc.code}: {message}") from exc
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
    raise DispatchError(f"request failed: {last_error}")


def existing_deployment(api_url, repo, token, target_sha, workflow=WORKFLOW):
    status, data = _request(
        f"{api_url.rstrip('/')}/repos/{repo}/actions/workflows/{workflow}"
        f"/runs?per_page=50", token)
    for run in (data or {}).get("workflow_runs", []):
        if (run.get("head_sha") == target_sha
                and run.get("status") in ("queued", "in_progress", "pending",
                                          "requested", "waiting")):
            return run.get("id")
    return None


def dispatch_for_content(api_url, repo, token, target_sha, state, products,
                         workflow=WORKFLOW, log=print):
    """Return 'no-op', 'duplicate' or 'dispatched'; raise DispatchError."""
    if not target_sha:
        raise DispatchError("no persisted content SHA to deploy")
    if not payload_changed(products, state):
        log("no-op: deployed state already matches the persisted payload")
        return "no-op"
    duplicate = existing_deployment(api_url, repo, token, target_sha, workflow)
    if duplicate:
        log(f"duplicate: deployment run {duplicate} already active for "
            f"{target_sha}; not dispatching")
        return "duplicate"
    status, _ = _request(
        f"{api_url.rstrip('/')}/repos/{repo}/actions/workflows/{workflow}"
        f"/dispatches", token, method="POST",
        body={"ref": "pages-recovery",
              "inputs": {"ref": target_sha, "allow_rollback": "false",
                         "rollback_reason": ""}})
    if status not in (201, 204):
        raise DispatchError(f"dispatch rejected with HTTP {status}")
    log(f"dispatched {workflow} on pages-recovery for {target_sha}")
    return "dispatched"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--target-sha", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--checkout", default=".")
    parser.add_argument("--workflow", default=WORKFLOW)
    parser.add_argument("--api-url", default="https://api.github.com")
    parser.add_argument("--token-env", default="GITHUB_TOKEN")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    token = __import__("os").environ.get(args.token_env, "")
    if not token:
        print(f"FAIL: {args.token_env} is not set", file=sys.stderr)
        return 1
    head = subprocess.run(["git", "-C", args.checkout, "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    if head.returncode != 0 or head.stdout.strip() != args.target_sha:
        print("FAIL: checkout HEAD is not the persisted content SHA",
              file=sys.stderr)
        return 1
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from publish_ledger import capture
    state = (json.loads(Path(args.state).read_text())
             if Path(args.state).is_file() else {})
    try:
        result = dispatch_for_content(
            args.api_url, args.repo, token, args.target_sha, state,
            capture(Path(args.checkout) / "site"),
            workflow=args.workflow)
    except DispatchError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"handoff result: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
