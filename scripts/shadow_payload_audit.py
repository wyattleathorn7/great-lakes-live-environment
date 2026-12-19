#!/usr/bin/env python3
"""Shadow audit for artifact-authoritative publishing (isolated, read-only).

Composes a candidate Pages payload from the builder artifacts of an existing
workflow run, overlays them onto the commit the run started from, and compares
the result byte-for-byte with the commit the publisher actually produced.
Nothing is written to the repository, GitHub, or the live site: artifacts are
read through the API, the comparison trees live in a temporary directory.

This is migration verification tooling, not part of the live pipeline.

Commands:
    manifest --root DIR --out FILE
    list-artifacts --repo OWNER/NAME --run-id ID
    compose --repo OWNER/NAME --run-id ID --base COMMIT --out DIR
    compare --tree DIR --expected COMMIT --out REPORT [--paths site kml output/state]
    integrity --tree DIR --base-url URL [--repo-root DIR]

Exit codes: 0 = ok, 1 = differing/missing/extra files or gate failure,
2 = usage/environment error.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
UA = {"User-Agent": "great-lakes-live-environment shadow-audit/1"}


class AuditError(RuntimeError):
    pass


# ---------------------------------------------------------------- helpers

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_from_env(name="GITHUB_TOKEN"):
    token = os.environ.get(name, "")
    if not token:
        raise AuditError(f"{name} is not set")
    return token


def api_request(url, token, *, accept="application/vnd.github+json"):
    headers = dict(UA)
    headers["Authorization"] = f"Bearer {token}"
    headers["Accept"] = accept
    headers["X-GitHub-Api-Version"] = "2022-11-28"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise AuditError(f"HTTP {exc.code} for {url}: "
                         f"{exc.read()[:200]!r}") from exc
    except urllib.error.URLError as exc:
        raise AuditError(f"request failed for {url}: {exc}") from exc


def git(*args, input_bytes=None):
    result = subprocess.run(["git", *args], check=True, capture_output=True,
                            input=input_bytes)
    return result.stdout


def extract_commit(commit, out_dir):
    """Materialize one commit into out_dir without touching the worktree."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    archive = git("archive", commit)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out_dir)
    return out_dir


def list_artifacts(repo, run_id, token):
    artifacts = []
    page = 1
    while True:
        raw = api_request(
            f"{API}/repos/{repo}/actions/runs/{run_id}/artifacts"
            f"?per_page=100&page={page}", token)
        data = json.loads(raw)
        batch = data.get("artifacts", [])
        artifacts.extend(batch)
        if len(batch) < 100:
            return artifacts
        page += 1


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download_artifact(repo, artifact, token, dest):
    """API returns 302 to a signed URL; fetch the bytes without the token."""
    url = f"{API}/repos/{repo}/actions/artifacts/{artifact['id']}/zip"
    headers = dict(UA)
    headers.update({"Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28"})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(urllib.request.Request(url, headers=headers), timeout=120)
        raise AuditError("artifact download did not redirect")
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise AuditError(
                f"HTTP {exc.code} for artifact {artifact['id']}") from exc
        location = exc.headers.get("Location")
    if not location:
        raise AuditError("artifact download redirect has no Location")
    with urllib.request.urlopen(
            urllib.request.Request(location, headers=dict(UA)),
            timeout=300) as response:
        raw = response.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return dest


def unzip(zip_path, out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name = member.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise AuditError(f"unsafe artifact member: {name!r}")
            archive.extract(member, out_dir)
    return out_dir


def overlay(source, target):
    """Mirror the publisher's `cp -r artifacts/site-*/... ./` merge."""
    source, target = Path(source), Path(target)
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        dest = target / rel
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)


# ---------------------------------------------------------------- commands

def cmd_manifest(args):
    root = Path(args.root)
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        lines.append(f"{sha256_file(path)}  {path.relative_to(root)}")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"manifest: {len(lines)} files -> {args.out}")
    return 0


def cmd_list_artifacts(args):
    token = token_from_env(args.token_env)
    artifacts = list_artifacts(args.repo, args.run_id, token)
    for artifact in artifacts:
        print(f"{artifact['id']}  {artifact['name']}  "
              f"{artifact['size_in_bytes']} bytes  "
              f"expired={artifact['expired']}")
    print(f"{len(artifacts)} artifacts")
    return 0


def cmd_compose(args):
    token = token_from_env(args.token_env)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tree = out / "tree"
    extract_commit(args.base, tree)
    artifacts = [a for a in list_artifacts(args.repo, args.run_id, token)
                 if a["name"].startswith("site-") and not a["expired"]]
    if not artifacts:
        raise AuditError("no unexpired site-* artifacts in run")
    used = []
    for artifact in sorted(artifacts, key=lambda a: a["name"]):
        zip_path = out / "artifacts" / f"{artifact['name']}.zip"
        unpacked = out / "artifacts" / artifact["name"]
        download_artifact(args.repo, artifact, token, zip_path)
        unzip(zip_path, unpacked)
        overlay(unpacked, tree)
        used.append({"name": artifact["name"], "id": artifact["id"],
                     "size_in_bytes": artifact["size_in_bytes"],
                     "digest": artifact.get("digest")})
        print(f"overlaid {artifact['name']} ({artifact['size_in_bytes']} bytes)")
    (out / "compose.json").write_text(json.dumps({
        "repo": args.repo, "run_id": args.run_id, "base": args.base,
        "artifacts": used}, indent=2) + "\n")
    print(f"composed {len(used)} artifacts onto {args.base} -> {tree}")
    return 0


def _walk(root, paths):
    files = {}
    for prefix in paths:
        base = Path(root) / prefix
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = path
    return files


def cmd_compare(args):
    expected_tree = Path(args.tree).parent / "expected"
    extract_commit(args.expected, expected_tree)
    excluded = set(args.exclude)
    actual = {k: v for k, v in _walk(args.tree, args.paths).items()
              if k not in excluded}
    expected = {k: v for k, v in _walk(expected_tree, args.paths).items()
                if k not in excluded}
    report = {"expected": args.expected, "tree": str(args.tree),
              "paths": args.paths, "excluded": sorted(excluded),
              "counts": {}, "differences": [],
              "coverage": {"basin": {}, "global": {}}}
    for name in ("basin", "global"):
        files = [rel for rel in expected if f"_{name}/" in rel]
        report["coverage"][name] = {"files": len(files), "differing": 0}
    same = differing = missing = extra = 0
    for rel in sorted(set(actual) | set(expected)):
        if rel in actual and rel in expected:
            if sha256_file(actual[rel]) == sha256_file(expected[rel]):
                same += 1
            else:
                differing += 1
                report["differences"].append({"path": rel, "status": "differ"})
                for name in ("basin", "global"):
                    if f"_{name}/" in rel:
                        report["coverage"][name]["differing"] += 1
        elif rel in expected:
            missing += 1
            report["differences"].append({"path": rel, "status": "missing"})
        else:
            extra += 1
            report["differences"].append({"path": rel, "status": "extra"})
    report["counts"] = {"identical": same, "differing": differing,
                        "missing": missing, "extra": extra,
                        "expected_total": len(expected)}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("counts", "coverage")}, indent=2))
    if differing or missing:
        for item in report["differences"][:10]:
            print(f"  {item['status']}: {item['path']}")
        print(f"FAIL: {differing} differing, {missing} missing -> {args.out}")
        return 1
    print(f"OK: every expected file matches ({same} identical, "
          f"{extra} extra) -> {args.out}")
    return 0


def cmd_integrity(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import verify_site_integrity
    # No repo root by default: a payload is not a Git checkout, so the
    # tracked-asset check must be skipped rather than pointed at this repo.
    repo_root = Path(args.repo_root) if args.repo_root else Path(args.tree)
    failures = verify_site_integrity.check_site(
        Path(args.tree) / "site", args.base_url, repo_root=repo_root)
    for rel, why in failures:
        print(f"FAIL {rel}: {why}")
    print(f"integrity: {len(failures)} failure(s)")
    return 0 if not failures else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("manifest")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_manifest)
    p = sub.add_parser("list-artifacts")
    p.add_argument("--repo", required=True)
    p.add_argument("--run-id", type=int, required=True)
    p.add_argument("--token-env", default="GITHUB_TOKEN")
    p.set_defaults(func=cmd_list_artifacts)
    p = sub.add_parser("compose")
    p.add_argument("--repo", required=True)
    p.add_argument("--run-id", type=int, required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--token-env", default="GITHUB_TOKEN")
    p.set_defaults(func=cmd_compose)
    p = sub.add_parser("compare")
    p.add_argument("--tree", required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--paths", nargs="+",
                   default=["site", "kml", "output/state"])
    p.add_argument(
        "--exclude", nargs="+", default=["output/state/publish_ledger.json"],
        help="publisher-derived files not shipped in builder artifacts "
             "(the ledger is verified by the ledger gate, not by parity)")
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("integrity")
    p.add_argument("--tree", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--repo-root", default=None)
    p.set_defaults(func=cmd_integrity)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except AuditError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
