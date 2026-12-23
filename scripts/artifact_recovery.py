#!/usr/bin/env python3
"""Artifact-mode recovery: deploy a retained Pages payload without a git checkout.

The github-pages deployment currently requires a Git ref whose ``site/`` tree
carries every raster.  This module is the migration path: a previously
uploaded ``github-pages`` payload artifact is resolved by id, staged into an
isolated directory with full content validation, and verified against the
durable deployment lineage before anything may be deployed.

It never writes the repository, never modifies ``main`` or ``pages-recovery``,
and never touches the live site.  The deployment-state ref remains the only
write target, through the existing compare-and-swap helpers.

Commands:
    resolve --repo OWNER/NAME --artifact-id ID [--name github-pages]
    stage   --zip FILE --out DIR [--manifest FILE]
    verify  --payload DIR --state FILE [--manifest FILE] [--allow-rollback]

Exit codes: 0 = ok, 1 = rejected/verification failure, 2 = usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import deployment_state
from artifact_identity import InvalidArtifact, fetch_artifact
from remote_content import (InvalidRemoteContent, validate_json_bytes,
                            validate_kml_bytes, validate_metadata_json_bytes,
                            validate_png_bytes)

DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
DEFAULT_NAME = "github-pages"


class RecoveryError(RuntimeError):
    """The artifact cannot be trusted for recovery."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download_artifact(repo, artifact_id, token, dest, api_url=None,
                      timeout=300):
    """Download an artifact zip via the API's signed-URL redirect."""
    base = (api_url or os.environ.get("GITHUB_API_URL",
                                     "https://api.github.com")).rstrip("/")
    url = f"{base}/repos/{repo}/actions/artifacts/{artifact_id}/zip"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "great-lakes-live-environment artifact-recovery/1",
    }
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(urllib.request.Request(url, headers=headers),
                    timeout=120)
        raise RecoveryError("artifact download did not redirect")
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise RecoveryError(
                f"artifact download failed: HTTP {exc.code}") from exc
        location = exc.headers.get("Location")
    if not location:
        raise RecoveryError("artifact download redirect has no Location")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(location, timeout=timeout) as response:
        dest.write_bytes(response.read())
    return dest


# ---------------------------------------------------------------- resolve

def resolve(*, repo, artifact_id, token, api_url, name=DEFAULT_NAME,
            timeout=30, sleep=None):
    """Return the normalized identity of a retained Pages payload artifact."""
    kwargs = {"timeout": timeout}
    if sleep is not None:
        kwargs["sleep"] = sleep
    data = fetch_artifact(artifact_id, repo, token, api_url, **kwargs)
    try:
        returned_id = int(data.get("id"))
    except (TypeError, ValueError):
        raise RecoveryError("artifact response has no numeric id")
    if returned_id != int(artifact_id):
        raise RecoveryError(
            f"artifact id {returned_id} != requested {artifact_id}")
    if data.get("name") != name:
        raise RecoveryError(
            f"artifact name {data.get('name')!r} != expected {name!r}")
    if data.get("expired") is not False:
        raise RecoveryError("artifact is expired or expiry is unknown")
    digest = data.get("digest")
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise RecoveryError(f"missing or invalid artifact digest: {digest!r}")
    run = data.get("workflow_run") or {}
    if not run.get("id") or not run.get("head_sha"):
        raise RecoveryError("artifact has no workflow_run identity")
    return {
        "artifact_id": returned_id,
        "name": name,
        "digest": digest,
        "size_in_bytes": int(data.get("size_in_bytes") or 0),
        "created_at": data.get("created_at"),
        "expires_at": data.get("expires_at"),
        "run_id": str(run["id"]),
        "run_head_sha": run["head_sha"],
        "repository_id": run.get("repository_id"),
        "head_repository_id": run.get("head_repository_id"),
    }


# ---------------------------------------------------------------- stage

def _validate_member(member):
    name = member.filename
    if name.startswith("/") or ".." in Path(name).parts:
        raise RecoveryError(f"unsafe artifact member: {name!r}")
    mode = (member.external_attr >> 16) & 0xFFFF
    if stat.S_ISLNK(mode):
        raise RecoveryError(f"symlink in artifact: {name!r}")


def _validate_content(path):
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".png":
        validate_png_bytes(data)
    elif suffix == ".kml":
        validate_kml_bytes(data)
    elif suffix == ".json":
        if path.name == "metadata.json":
            validate_metadata_json_bytes(data)
        else:
            validate_json_bytes(data)
    elif not data:
        raise RecoveryError(f"empty file in payload: {path}")


def _extract_payload_tar(tar_path, out_dir):
    """Unpack the Pages artifact's inner tar with the same safety rules."""
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            name = member.name
            if name.startswith("/") or ".." in Path(name).parts:
                raise RecoveryError(f"unsafe payload member: {name!r}")
            if (member.issym() or member.islnk() or member.isdev()
                    or member.isfifo()):
                raise RecoveryError(f"unsupported payload member: {name!r}")
        tar.extractall(out_dir, filter="data")
    tar_path.unlink()


def stage(zip_path, out_dir):
    """Extract an artifact zip into out_dir with full content validation."""
    zip_path, out_dir = Path(zip_path), Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            _validate_member(member)
        archive.extractall(out_dir)
    # upload-pages-artifact wraps the payload as a single inner tar.
    for nested in sorted(p for p in out_dir.rglob("*.tar") if p.is_file()):
        _extract_payload_tar(nested, out_dir)
    files = 0
    for path in sorted(out_dir.rglob("*")):
        if path.is_symlink():
            raise RecoveryError(f"symlink in payload: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise RecoveryError(f"not a regular file: {path}")
        _validate_content(path)
        files += 1
    if files == 0:
        raise RecoveryError("artifact payload is empty")
    _, manifest_sha = deployment_state.payload_manifest(out_dir)
    return {"files": files, "manifest_sha256": manifest_sha}


# ---------------------------------------------------------------- verify

def _known_manifests(state):
    known = {}
    for record in state.get("history") or []:
        if record.get("manifest_sha256"):
            known.setdefault(record["manifest_sha256"],
                             f"history run {record.get('run_id')}")
    last = state.get("last_payload") or {}
    if last.get("manifest_sha256"):
        known[last["manifest_sha256"]] = "last_payload"
    pending = state.get("pending") or {}
    if pending.get("manifest_sha256"):
        known[pending["manifest_sha256"]] = "pending"
    return known


def _payload_files(root):
    root = Path(root)
    entries = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in list(dirnames):
            if (base / name).is_symlink():
                raise RecoveryError(
                    f"symlink not allowed in payload: "
                    f"{(base / name).relative_to(root).as_posix()}")
        for name in filenames:
            path = base / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                raise RecoveryError(f"symlink not allowed in payload: {rel}")
            if not path.is_file():
                raise RecoveryError(f"not a regular file in payload: {rel}")
            size, digest = deployment_state._file_digest(path)
            entries.append({"path": rel, "bytes": size, "sha256": digest})
    entries.sort(key=lambda entry: entry["path"])
    return entries


# upload-pages-artifact does not carry the zero-byte .nojekyll marker, while
# the recorded payload manifest counted it.  It is normalized away on BOTH
# sides (recorded pending lists and staged payloads) and never silently
# dropped: the exception is reported in every verify result.
PAYLOAD_NORMALIZATION = (".nojekyll",)


def _normalized(entries):
    return [entry for entry in entries
            if entry.get("path") not in PAYLOAD_NORMALIZATION]


def verify(payload, state_path, *, allow_rollback=False):
    """Check a staged payload against the durable deployment lineage.

    Returns a report dict; raises RecoveryError when the payload must not be
    deployed.  A pending intent may only be resumed by the exact payload it
    was recorded for (file list, sizes and SHA-256, normalized for the
    documented .nojekyll exception); deployed product manifests must match
    byte-for-byte.  A rollback is only possible with explicit authorization.
    """
    payload, state_path = Path(payload), Path(state_path)
    if not payload.is_dir():
        raise RecoveryError(f"payload directory missing: {payload}")
    if not state_path.is_file():
        raise RecoveryError(f"deployment state missing: {state_path}")
    state = deployment_state.load(state_path)
    entries = _payload_files(payload)
    normalized = _normalized(entries)
    _, manifest_sha = deployment_state.canonical_payload(
        [(entry["path"], entry["bytes"], entry["sha256"])
         for entry in normalized])
    total_bytes = sum(entry["bytes"] for entry in entries)
    known = _known_manifests(state)
    pending = state.get("pending")
    pending_mismatches = []
    if pending:
        recorded = _normalized((pending.get("payload") or {}).get("files") or [])
        by_path = {entry["path"]: entry for entry in normalized}
        for entry in recorded:
            staged = by_path.pop(entry["path"], None)
            if staged is None:
                pending_mismatches.append(f"{entry['path']}: missing")
            elif (staged["bytes"] != entry["bytes"]
                  or staged["sha256"] != entry["sha256"]):
                pending_mismatches.append(f"{entry['path']}: differs")
        for path in sorted(by_path):
            pending_mismatches.append(f"{path}: unexpected")
        if pending_mismatches:
            raise RecoveryError(
                f"pending deployment from run {pending.get('run_id')} "
                f"({pending.get('state')}) must be reconciled first: "
                + "; ".join(pending_mismatches[:5]))
    candidate = deployment_state._capture(payload)
    # Byte-exactness against the accepted lineage: the version check alone
    # would accept a swapped raster that kept the same metadata.
    content_mismatches = []
    for directory, entry in (state.get("deployed") or {}).items():
        new = candidate.get(directory)
        if new is None:
            continue  # reported as missing by check()
        for key in ("metadata_sha256", "current_png_sha256",
                    "legend_png_sha256"):
            if entry.get(key) != new.get(key):
                content_mismatches.append(
                    f"{directory}: {key} differs from the deployed manifest")
    if content_mismatches and not allow_rollback:
        raise RecoveryError("; ".join(content_mismatches[:5]))
    problems = deployment_state.check(
        state, candidate, allow_rollback=allow_rollback)
    if problems and not allow_rollback:
        raise RecoveryError("; ".join(problems))
    report = {
        "manifest_sha256": manifest_sha,
        "lineage_match": known.get(manifest_sha),
        "products": len(candidate),
        "files": len(entries),
        "total_bytes": total_bytes,
        "normalization": list(PAYLOAD_NORMALIZATION),
        "content_mismatches": content_mismatches,
        "problems": problems,
        "allow_rollback": allow_rollback,
    }
    if allow_rollback and problems:
        if manifest_sha not in known:
            report["lineage_warning"] = (
                "payload manifest is not in the recorded lineage "
                "(history keeps the last 20 deployments); per-product "
                "manifests still identify the content")
    return report


def lineage(state, artifact_id):
    """Return the recorded deployment identity for one transport artifact."""
    artifact_id = str(artifact_id)
    records = []
    last = state.get("last_payload") or {}
    if last:
        records.append(("last_payload", last))
    for record in reversed(state.get("history") or []):
        records.append((f"history run {record.get('run_id')}", record))
    for label, record in records:
        transport = record.get("transport_artifact") or {}
        if str(transport.get("artifact_id")) == artifact_id:
            return {
                "label": label,
                "artifact_id": artifact_id,
                "artifact_digest": transport.get("digest"),
                "manifest_sha256": record.get("manifest_sha256"),
                "commit": record.get("commit"),
                "run_id": record.get("run_id"),
                "file_count": record.get("file_count"),
                "total_bytes": record.get("total_bytes"),
                "deployed_utc": record.get("deployed_utc")
                or record.get("recorded_utc"),
            }
    raise RecoveryError(
        f"artifact {artifact_id} is not recorded in the deployment lineage")


# ---------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--token-env", default="GITHUB_TOKEN")
    parser.add_argument("--api-url", default=os.environ.get(
        "GITHUB_API_URL", "https://api.github.com"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("resolve")
    p.add_argument("--repo", required=True)
    p.add_argument("--artifact-id", type=int, required=True)
    p.add_argument("--name", default=DEFAULT_NAME)
    p = sub.add_parser("stage")
    p.add_argument("--zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default=None)
    p = sub.add_parser("download")
    p.add_argument("--repo", required=True)
    p.add_argument("--artifact-id", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default=DEFAULT_NAME)
    p = sub.add_parser("lineage")
    p.add_argument("--state", required=True)
    p.add_argument("--artifact-id", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--payload", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--allow-rollback", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "resolve":
            token = os.environ.get(args.token_env, "")
            if not token:
                print(f"FAIL: {args.token_env} is not set", file=sys.stderr)
                return 2
            print(json.dumps(resolve(
                repo=args.repo, artifact_id=args.artifact_id, token=token,
                api_url=args.api_url, name=args.name), indent=2))
            return 0
        if args.command == "stage":
            result = stage(args.zip, args.out)
            if args.manifest:
                Path(args.manifest).write_text(
                    json.dumps(result, indent=2) + "\n")
            print(json.dumps(result))
            return 0
        if args.command == "download":
            token = os.environ.get(args.token_env, "")
            if not token:
                print(f"FAIL: {args.token_env} is not set", file=sys.stderr)
                return 2
            identity = resolve(
                repo=args.repo, artifact_id=args.artifact_id, token=token,
                api_url=args.api_url, name=args.name)
            path = download_artifact(
                args.repo, args.artifact_id, token, args.out, api_url=args.api_url)
            print(json.dumps({"path": str(path), "identity": identity}))
            return 0
        if args.command == "lineage":
            state = deployment_state.load(args.state)
            print(json.dumps(lineage(state, args.artifact_id), indent=2))
            return 0
        report = verify(args.payload, args.state,
                        allow_rollback=args.allow_rollback)
        print(json.dumps(report, indent=2))
        return 0
    except (RecoveryError, InvalidArtifact, InvalidRemoteContent,
            ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
