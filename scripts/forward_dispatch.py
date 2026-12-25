#!/usr/bin/env python3
"""Forward a workflow_dispatch that arrived on main to pages-recovery.

The github-pages environment authorizes only pages-recovery. External cron
dispatches still target main, so a dedicated forwarding job re-dispatches the
same workflow on pages-recovery after proving both refs point at the same
commit. When pages-recovery is strictly behind main (main is a descendant),
the target is fast-forwarded first -- never forced -- so a persist job that
pushed to main but failed before synchronizing cannot deadlock every cadence.
A diverged pair still refuses. The token is read from the environment and
never logged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
SOURCE_REF = "refs/heads/main"
TARGET_REF = "refs/heads/pages-recovery"


class ForwardError(RuntimeError):
    """A refusal or API failure; forwarding must not be reported as done."""


def _api(api_url, path):
    return api_url.rstrip("/") + path


def _request(url, token, *, method="GET", body=None, timeout=30,
             max_attempts=3, sleep=time.sleep):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "great-lakes-live-environment forwarder/1",
    }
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
                status = response.status
                raw = response.read()
            return status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as exc:
            message = exc.read().decode("utf-8", "replace")[:500]
            headers = exc.headers or {}
            rate_limited = (exc.code == 403 and (
                headers.get("X-RateLimit-Remaining") == "0"
                or "rate limit" in message.lower()))
            if exc.code not in RETRYABLE_STATUS and not rate_limited:
                raise ForwardError(f"HTTP {exc.code}: {message}") from exc
            last_error = exc
            if attempt == max_attempts - 1:
                break
            retry_after = headers.get("Retry-After")
            reset = headers.get("X-RateLimit-Reset")
            try:
                if retry_after:
                    delay = float(retry_after)
                elif rate_limited and reset:
                    delay = max(1.0, float(reset) - time.time())
                elif rate_limited:
                    delay = 60.0
                else:
                    delay = 2 ** attempt
            except (TypeError, ValueError):
                delay = 60.0 if rate_limited else 2 ** attempt
            # Retry rate-limit 403s without holding a dispatch runner for an
            # entire primary-rate-limit reset window.
            sleep(max(1.0, min(60.0, delay)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                break
            sleep(min(30.0, 2 ** attempt))
    raise ForwardError(f"request failed: {last_error}")


def ref_sha(api_url, repo, token, ref_name, **kwargs):
    status, data = _request(
        _api(api_url, f"/repos/{repo}/git/ref/heads/{ref_name}"), token, **kwargs)
    if status != 200 or not isinstance(data, dict):
        raise ForwardError(f"cannot read ref {ref_name}: HTTP {status}")
    sha = (data.get("object") or {}).get("sha")
    if not sha:
        raise ForwardError(f"ref {ref_name} has no commit SHA")
    return sha


def compare_refs(api_url, repo, token, base_sha, head_sha, **kwargs):
    """Return the GitHub compare payload for base...head."""
    status, data = _request(
        _api(api_url, f"/repos/{repo}/compare/{base_sha}...{head_sha}"),
        token, **kwargs)
    if status != 200 or not isinstance(data, dict):
        raise ForwardError(
            f"cannot compare {base_sha}...{head_sha}: HTTP {status}")
    return data


def fast_forward_ref(api_url, repo, token, ref_name, sha, **kwargs):
    """Fast-forward ref_name to sha with force=false; never forces."""
    status, data = _request(
        _api(api_url, f"/repos/{repo}/git/refs/heads/{ref_name}"),
        token, method="PATCH", body={"sha": sha, "force": False}, **kwargs)
    if status != 200:
        raise ForwardError(
            f"fast-forward of {ref_name} to {sha} rejected with HTTP {status}")
    updated = ((data or {}).get("object") or {}).get("sha")
    return updated or ref_sha(api_url, repo, token, ref_name, **kwargs)


def parse_inputs(pairs, expected):
    inputs = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ForwardError(f"malformed input {pair!r}; expected name=value")
        name, value = pair.split("=", 1)
        if name not in expected:
            raise ForwardError(f"unexpected input {name!r}")
        if name in inputs:
            raise ForwardError(f"duplicate input {name!r}")
        inputs[name] = value
    return inputs


def forward(*, api_url, repo, workflow, source_ref, target_ref, inputs,
            token, log=print, **request_kwargs):
    """Return the dispatch status after proving SHA equality, or raise."""
    if source_ref != SOURCE_REF:
        raise ForwardError(
            f"refusing to forward from unexpected ref {source_ref!r}")
    if target_ref != TARGET_REF:
        raise ForwardError(
            f"refusing to forward to unexpected ref {target_ref!r}")
    if not workflow or "/" in workflow or not workflow.endswith(".yml"):
        raise ForwardError(f"invalid workflow identifier {workflow!r}")
    source_sha = ref_sha(api_url, repo, token, "main", **request_kwargs)
    target_sha = ref_sha(api_url, repo, token, "pages-recovery", **request_kwargs)
    if source_sha != target_sha:
        # Self-heal only a strictly-behind target: main must be a
        # descendant of pages-recovery (compare status "ahead",
        # behind_by 0). A diverged pair still refuses.
        compare = compare_refs(api_url, repo, token,
                               target_sha, source_sha, **request_kwargs)
        status = compare.get("status")
        ahead_by = compare.get("ahead_by") or 0
        behind_by = compare.get("behind_by") or 0
        if status != "ahead" or ahead_by <= 0 or behind_by != 0:
            raise ForwardError(
                f"main {source_sha} != pages-recovery {target_sha} "
                f"(status={status}, ahead_by={ahead_by}, "
                f"behind_by={behind_by}); refusing to forward")
        log(f"pages-recovery {target_sha} is {ahead_by} commit(s) behind "
            f"main {source_sha}; fast-forwarding")
        target_sha = fast_forward_ref(
            api_url, repo, token, "pages-recovery", source_sha, **request_kwargs)
        if target_sha != source_sha:
            raise ForwardError(
                f"fast-forward did not converge: main {source_sha} != "
                f"pages-recovery {target_sha}")
    log(f"forwarding workflow={workflow} source={source_ref} "
        f"target={target_ref} main={source_sha} pages-recovery={target_sha} "
        f"inputs={sorted(inputs)}")
    status, _ = _request(
        _api(api_url, f"/repos/{repo}/actions/workflows/{workflow}/dispatches"),
        token, method="POST", body={"ref": "pages-recovery", "inputs": inputs},
        **request_kwargs)
    if status not in (201, 204):
        raise ForwardError(f"dispatch rejected with HTTP {status}")
    log(f"forwarded: HTTP {status}")
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--source-ref", required=True)
    parser.add_argument("--target-ref", default=TARGET_REF)
    parser.add_argument("--input", action="append", default=[],
                        help="name=value, preserved exactly")
    parser.add_argument("--expected-input", action="append", default=[])
    parser.add_argument("--token-env", default="GITHUB_TOKEN")
    parser.add_argument("--api-url", default=os.environ.get(
        "GITHUB_API_URL", "https://api.github.com"))
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args(argv)

    token = os.environ.get(args.token_env, "")
    if not token:
        print(f"FAIL: {args.token_env} is not set", file=sys.stderr)
        return 1
    try:
        inputs = parse_inputs(args.input, set(args.expected_input))
        forward(api_url=args.api_url, repo=args.repo, workflow=args.workflow,
                source_ref=args.source_ref, target_ref=args.target_ref,
                inputs=inputs, token=token,
                max_attempts=args.max_attempts)
    except ForwardError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
