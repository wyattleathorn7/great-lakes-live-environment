#!/usr/bin/env python3
"""Deploy a Pages artifact with a unique, repository-backed build version.

The stock actions/deploy-pages action always uses GITHUB_SHA as
pages_build_version. This repository publishes changing artifacts without
changing its source commit, so that value is reused across deployments.
Use the compare-and-swap deployment-state commit created for this exact
publication instead. It is a real repository commit, unique per publication,
and adds no commits beyond the existing deployment-state ledger.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_VERSION = "2022-11-28"
SUCCESS = {"succeed"}
FAILURE = {
    "deployment_failed",
    "deployment_content_failed",
    "deployment_cancelled",
    "deployment_lost",
}
TRANSIENT = {"not_found", "unknown_status", "deployment_attempt_error"}


class DeployError(RuntimeError):
    pass


def request_json(url: str, *, method: str = "GET", token: str | None = None,
                 body: dict | None = None, timeout: int = 60) -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
        "User-Agent": "great-lakes-live-environment-pages-deployer",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, separators=(",", ":")).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:2000]
        raise DeployError(f"GitHub API HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DeployError(f"GitHub API transport error: {exc}") from exc


def get_oidc_token() -> str:
    url = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
    bearer = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
    if not url or not bearer:
        raise DeployError("Actions OIDC token endpoint is unavailable; check id-token: write.")
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"bearer {bearer}",
                 "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read())
    except Exception as exc:
        raise DeployError(f"Could not obtain GitHub Pages OIDC token: {exc}") from exc
    token = payload.get("value")
    if not token:
        raise DeployError("OIDC token endpoint returned no token.")
    return token


def main() -> int:
    artifact_id = os.environ.get("ARTIFACT_ID", "").strip()
    build_version_file = os.environ.get("BUILD_VERSION_FILE", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not artifact_id.isdigit() or not build_version_file or not repo or not token:
        raise DeployError("ARTIFACT_ID, BUILD_VERSION_FILE, GITHUB_REPOSITORY and GITHUB_TOKEN are required.")
    build_version = Path(build_version_file).read_text().strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", build_version):
        raise DeployError("Deployment-state commit SHA is missing or invalid; refusing a non-unique Pages deployment.")
    owner, name = repo.split("/", 1)
    base = f"{api}/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(name)}"
    oidc = get_oidc_token()

    print(f"Uploading Pages artifact identity {artifact_id}")
    print(f"Unique Pages build version: {build_version}")
    deployment = request_json(
        f"{base}/pages/deployments",
        method="POST",
        token=token,
        body={
            "artifact_id": int(artifact_id),
            "pages_build_version": build_version,
            "oidc_token": oidc,
        },
    )
    deployment_id = str(deployment.get("id") or
                        (deployment.get("status_url") or "").rstrip("/").split("/")[-1])
    page_url = deployment.get("page_url") or ""
    if not deployment_id:
        raise DeployError(f"Pages API returned no deployment ID: {deployment}")
    print(f"Created unique Pages deployment ID: {deployment_id}")

    deadline = time.monotonic() + 600
    interval = 5.0
    last_status = None
    errors = 0
    while time.monotonic() < deadline:
        time.sleep(interval)
        try:
            status = request_json(
                f"{base}/pages/deployments/{urllib.parse.quote(deployment_id, safe='')}",
                token=token,
            )
            last_status = status.get("status")
            if status.get("page_url"):
                page_url = status["page_url"]
            if last_status in SUCCESS:
                if not page_url:
                    raise DeployError("Pages deployment succeeded but returned no page URL.")
                print("GitHub Pages reported deployment success.")
                output = os.environ.get("GITHUB_OUTPUT")
                if output:
                    with open(output, "a", encoding="utf-8") as handle:
                        handle.write(f"page_url={page_url}\n")
                        handle.write(f"deployment_id={deployment_id}\n")
                        handle.write(f"build_version={build_version}\n")
                summary = os.environ.get("GITHUB_STEP_SUMMARY")
                if summary:
                    with open(summary, "a", encoding="utf-8") as handle:
                        handle.write("### GitHub Pages deployment\n")
                        handle.write(f"- URL: {page_url}\n")
                        handle.write(f"- Unique build version: `{build_version}`\n")
                        handle.write(f"- Artifact ID: `{artifact_id}`\n")
                        handle.write(f"- Deployment ID: `{deployment_id}`\n")
                return 0
            if last_status in FAILURE:
                raise DeployError(f"GitHub Pages deployment ended with status: {last_status}")
            if last_status in TRANSIENT:
                print(f"Pages status temporarily unavailable ({last_status}); retrying.")
            else:
                print(f"Pages deployment status: {last_status or 'unknown'}")
            errors = 0
        except DeployError as exc:
            if "HTTP 404" in str(exc) or "HTTP 5" in str(exc) or "transport error" in str(exc):
                errors += 1
                print(f"Temporary Pages status check error ({errors}): {exc}")
                if errors >= 10:
                    raise
            else:
                raise
        interval = min(interval * 1.5, 30.0)

    raise DeployError(f"Timed out waiting for Pages deployment {deployment_id}; last status={last_status!r}.")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Pages deployment failed: {exc}", file=sys.stderr)
        sys.exit(1)
