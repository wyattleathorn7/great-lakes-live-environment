#!/usr/bin/env python3
"""Fetch and validate the uploaded Pages artifact identity.

The GitHub Actions Artifacts API exposes, for an artifact id:

    GET {GITHUB_API_URL}/repos/{owner}/{repo}/actions/artifacts/{artifact_id}
    permission: Actions (read)

returning at least ``id``, ``name``, ``size_in_bytes``, ``expired``,
``digest`` (``sha256:<64 hex>``), and ``workflow_run`` {``id``, ``head_sha``}.

That digest identifies the uploaded *archive*.  It does not prove the
contents that GitHub Pages later serves, and it is no substitute for the
canonical staged payload manifest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_VERSION = "2022-11-28"
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
UA = "great-lakes-live-environment artifact-identity/1"
# A freshly finalized artifact can briefly return 404 from the Artifacts API.
# Retry only that lookup, only on 404, with a bounded capped backoff.
LOOKUP_MAX_ATTEMPTS = 8
LOOKUP_DELAYS = (1, 2, 4, 8, 8, 8, 8)


class InvalidArtifact(ValueError):
    """The artifact metadata is missing or does not match the upload."""


def fetch_artifact(artifact_id, repo, token, api_url, timeout=30,
                   max_attempts=LOOKUP_MAX_ATTEMPTS, sleep=time.sleep):
    """Fetch artifact metadata, retrying ONLY a 404 visibility race.

    A just-finalized artifact may not be visible to the Artifacts API for a
    few seconds.  Every other HTTP error is raised immediately, and the
    returned document still goes through validate_artifact unchanged.
    """
    url = (f"{api_url.rstrip('/')}/repos/{repo}"
           f"/actions/artifacts/{artifact_id}")
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
        "User-Agent": UA,
    })
    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            if attempt >= max_attempts:
                raise InvalidArtifact(
                    f"artifact {artifact_id} not visible after "
                    f"{max_attempts} attempts (HTTP 404)") from exc
            sleep(LOOKUP_DELAYS[min(attempt - 1, len(LOOKUP_DELAYS) - 1)])
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidArtifact(f"artifact API returned malformed JSON: {exc}") from exc


def validate_artifact(data, *, artifact_id, name, run_id, run_head_sha,
                      source_commit_sha, repository_id):
    """Return the normalized identity record or raise InvalidArtifact.

    ``run_head_sha`` is the workflow run's dispatch SHA (GITHUB_SHA), which is
    what ``workflow_run.head_sha`` records.  ``source_commit_sha`` is the
    checkout whose contents were staged for deployment; it is carried for the
    pending-intent binding and is NOT compared with the run head.
    """
    if not isinstance(data, dict):
        raise InvalidArtifact("artifact API response is not an object")
    try:
        returned_id = int(data.get("id"))
    except (TypeError, ValueError):
        raise InvalidArtifact("artifact response has no numeric id")
    if returned_id != int(artifact_id):
        raise InvalidArtifact(
            f"artifact id {returned_id} != requested {artifact_id}")
    if data.get("name") != name:
        raise InvalidArtifact(
            f"artifact name {data.get('name')!r} != expected {name!r}")
    if data.get("expired") is not False:
        raise InvalidArtifact("artifact is expired or expiry is unknown")
    workflow_run = data.get("workflow_run")
    if not isinstance(workflow_run, dict):
        raise InvalidArtifact("artifact response has no workflow_run")
    if str(workflow_run.get("id")) != str(run_id):
        raise InvalidArtifact(
            f"artifact run {workflow_run.get('id')} != current run {run_id}")
    if workflow_run.get("head_sha") != run_head_sha:
        raise InvalidArtifact(
            f"artifact run head {workflow_run.get('head_sha')} != "
            f"dispatch SHA {run_head_sha}")
    expected_repo = str(repository_id)
    for field in ("repository_id", "head_repository_id"):
        value = workflow_run.get(field)
        if value is None or str(value) != expected_repo:
            raise InvalidArtifact(
                f"artifact {field} {value!r} != expected repository "
                f"{expected_repo}")
    digest = data.get("digest")
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise InvalidArtifact(f"missing or invalid artifact digest: {digest!r}")
    size = data.get("size_in_bytes")
    if not isinstance(size, int) or size <= 0:
        raise InvalidArtifact(f"invalid artifact size: {size!r}")
    return {
        "artifact_id": returned_id,
        "name": name,
        "digest": digest,
        "size_in_bytes": size,
        "run_id": str(run_id),
        "run_head_sha": run_head_sha,
        "source_commit_sha": source_commit_sha,
        "repository_id": expected_repo,
        "retrieved_utc": dt.datetime.now(
            dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--artifact-id", required=True)
    fetch.add_argument("--name", required=True)
    fetch.add_argument("--run-id", required=True)
    fetch.add_argument("--run-head-sha", required=True)
    fetch.add_argument("--source-commit-sha", required=True)
    fetch.add_argument("--repository-id", required=True)
    fetch.add_argument("--out", required=True)
    fetch.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args(argv)

    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    api_url = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    if not repo or not token:
        print("FAIL: GITHUB_REPOSITORY and GITHUB_TOKEN are required",
              file=sys.stderr)
        return 2
    try:
        data = fetch_artifact(args.artifact_id, repo, token, api_url,
                              timeout=args.timeout)
        record = validate_artifact(
            data, artifact_id=args.artifact_id, name=args.name,
            run_id=args.run_id, run_head_sha=args.run_head_sha,
            source_commit_sha=args.source_commit_sha,
            repository_id=args.repository_id)
    except (InvalidArtifact, urllib.error.URLError, OSError) as exc:
        print(f"FAIL: could not verify Pages artifact identity: {exc}",
              file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp-part")
    try:
        tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, out)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    print(f"artifact identity verified: id={record['artifact_id']} "
          f"digest={record['digest']} size={record['size_in_bytes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
