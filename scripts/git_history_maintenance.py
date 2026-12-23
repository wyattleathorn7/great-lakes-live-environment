#!/usr/bin/env python3
"""Reusable Git history maintenance for GLLE.

Permanent rule: the current working project is authoritative; generated
publication payloads are not retained in Git. This tool scans generated
history, prepares a fresh source-only history, verifies it, reports sizes,
supports resume, and requires explicit authorization before any remote
replacement. It is dry-run by default and never pushes without both
--authorize-replace and --confirm-replace.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

GENERATED_PREFIXES = ("site/", "kml/", "output/")
GENERATED_EXACT = {"deployment_state.json"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
SKIP_NAMES = {".DS_Store"}
SKIP_SUFFIXES = {".pyc"}
NULL_SHA = "0" * 40
ENTRY = re.compile(r"^:\d+ \d+ ([0-9a-f]+) ([0-9a-f]+) (\w+)\t(.*)$")
STATE_SCHEMA = 1


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_generated(path: str) -> bool:
    normalized = path.replace("\\", "/").lstrip("./")
    if normalized in GENERATED_EXACT:
        return True
    return any(normalized.startswith(prefix) for prefix in GENERATED_PREFIXES)


def _git(cwd, *args, check=True, capture=True):
    result = subprocess.run(["git", "-C", str(cwd), *args],
                            capture_output=capture, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def scan_generated_history(repo) -> dict:
    """Identify generated paths and unique blob IDs across every ref."""
    repo = Path(repo)
    log = _git(repo, "log", "--all", "--raw", "--no-abbrev",
               "--format=C %H").stdout
    path_versions = {}
    blob_paths = {}
    commits = set()
    for line in log.splitlines():
        if line.startswith("C "):
            commits.add(line[2:])
            continue
        match = ENTRY.match(line)
        if not match:
            continue
        old, new, _status, path = match.groups()
        if not is_generated(path):
            continue
        versions = path_versions.setdefault(path, set())
        for sha in (old, new):
            if sha == NULL_SHA:
                continue
            versions.add(sha)
            blob_paths.setdefault(sha, set()).add(path)
    return {
        "commits_scanned": len(commits),
        "generated_paths": len(path_versions),
        "path_version_pairs": sum(len(v) for v in path_versions.values()),
        "unique_generated_blobs": len(blob_paths),
        "top_paths": [
            {"path": path, "versions": len(shas)}
            for path, shas in sorted(path_versions.items(),
                                     key=lambda kv: -len(kv[1]))[:20]],
    }


def _copy_tree(source: Path, target: Path) -> dict:
    copied = 0
    total = 0
    for root, dirs, names in os.walk(source):
        root_path = Path(root)
        rel_root = root_path.relative_to(source)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS
                   and not is_generated((rel_root / d).as_posix() + "/")]
        for name in names:
            rel = (rel_root / name).as_posix()
            if name in SKIP_NAMES or Path(name).suffix in SKIP_SUFFIXES:
                continue
            if is_generated(rel):
                continue
            src = root_path / name
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
            total += src.stat().st_size
    return {"files": copied, "bytes": total}


def _repo_size_bytes(repo: Path) -> int:
    result = _git(repo, "count-objects", "-v").stdout
    values = {}
    for line in result.splitlines():
        key, _, value = line.partition(": ")
        values[key] = value
    return int(values.get("size-pack", "0")) + int(values.get("size", "0"))


def plan(repo, *, reported_size_kb=None) -> dict:
    repo = Path(repo).resolve()
    scan = scan_generated_history(repo)
    source_files = 0
    source_bytes = 0
    for root, dirs, names in os.walk(repo):
        root_path = Path(root)
        rel_root = root_path.relative_to(repo)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS
                   and not is_generated((rel_root / d).as_posix() + "/")]
        for name in names:
            rel = (rel_root / name).as_posix()
            if name in SKIP_NAMES or Path(name).suffix in SKIP_SUFFIXES:
                continue
            if is_generated(rel):
                continue
            source_files += 1
            source_bytes += (root_path / name).stat().st_size
    old_bytes = (_repo_size_bytes(repo) if reported_size_kb is None
                 else int(reported_size_kb) * 1024)
    shallow = _git(repo, "rev-parse", "--is-shallow-repository").stdout.strip() == "true"
    return {
        "repo": str(repo),
        "shallow": shallow,
        "warning": ("shallow clone: history scan is incomplete" if shallow else None),
        "head": _git(repo, "rev-parse", "HEAD").stdout.strip(),
        "generated": scan,
        "source_files": source_files,
        "source_raw_bytes": source_bytes,
        "old_git_bytes": old_bytes,
        "expected_result_bytes_low": source_bytes,
        "expected_result_bytes_high": source_bytes + max(8_000_000, source_bytes // 4),
        "note": "expected result is the fresh source-only history plus Git overhead",
    }


def prepare(repo, out_dir, *, message="Fresh history: current GLLE project",
            author_name="GLLE Maintenance",
            author_email="maintenance@localhost", reported_size_kb=None) -> dict:
    repo = Path(repo).resolve()
    out_dir = Path(out_dir).resolve()
    state_path = out_dir.parent / "maintenance_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("verified") and Path(state.get("fresh_repo", "")).is_dir():
            state["resumed"] = True
            return state
    if out_dir.exists():
        raise RuntimeError(f"refusing to overwrite existing fresh history: {out_dir}")
    info = plan(repo, reported_size_kb=reported_size_kb)
    out_dir.mkdir(parents=True)
    copied = _copy_tree(repo, out_dir)
    _git(out_dir, "init", "-q")
    _git(out_dir, "config", "user.name", author_name)
    _git(out_dir, "config", "user.email", author_email)
    _git(out_dir, "add", "-A")
    _git(out_dir, "commit", "-q", "-m", message)
    commit = _git(out_dir, "rev-parse", "HEAD").stdout.strip()
    verification = verify(out_dir)
    state = {
        "schema": STATE_SCHEMA,
        "phase": "verified-ready-for-authorization",
        "created_utc": utc_now(),
        "source_repo": str(repo),
        "source_head": info["head"],
        "generated": info["generated"],
        "old_git_bytes": info["old_git_bytes"],
        "fresh_repo": str(out_dir),
        "fresh_commit": commit,
        "fresh_files": copied["files"],
        "fresh_raw_bytes": copied["bytes"],
        "fresh_git_bytes": _repo_size_bytes(out_dir),
        "verified": verification["ok"],
        "verification": verification,
        "authorization_required": True,
        "remote_replaced": False,
    }
    state_path.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    return state


def verify(fresh_repo) -> dict:
    fresh_repo = Path(fresh_repo)
    scan = scan_generated_history(fresh_repo)
    ok = scan["generated_paths"] == 0 and scan["unique_generated_blobs"] == 0
    return {"ok": ok, **scan}


def resume(state_path) -> dict:
    state = json.loads(Path(state_path).read_text())
    fresh = Path(state.get("fresh_repo", ""))
    if state.get("remote_replaced"):
        state["resume"] = "remote already replaced"
    elif not fresh.is_dir():
        state["resume"] = "blocked: fresh history missing"
    elif not state.get("verified"):
        state["resume"] = "blocked: fresh history not verified"
    else:
        state["resume"] = "ready: verified fresh history; awaiting authorization"
    return state


def replace_remote(state_path, *, remote, branch, authorize, confirm) -> dict:
    if not authorize or not confirm:
        raise PermissionError(
            "remote replacement requires --authorize-replace and --confirm-replace")
    state = json.loads(Path(state_path).read_text())
    if not state.get("verified"):
        raise RuntimeError("fresh history is not verified")
    fresh = Path(state["fresh_repo"])
    _git(fresh, "push", "--force", remote,
         f"HEAD:refs/heads/{branch}")
    state.update(remote_replaced=True, remote=remote, branch=branch,
                 replaced_utc=utc_now(), phase="remote-replaced")
    Path(state_path).write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--repo", default=".")
    p.add_argument("--reported-size-kb", type=int)
    p = sub.add_parser("prepare")
    p.add_argument("--repo", default=".")
    p.add_argument("--out", required=True)
    p.add_argument("--message", default="Fresh history: current GLLE project")
    p.add_argument("--reported-size-kb", type=int)
    p = sub.add_parser("verify")
    p.add_argument("--fresh", required=True)
    p = sub.add_parser("status")
    p.add_argument("--state", required=True)
    p = sub.add_parser("replace")
    p.add_argument("--state", required=True)
    p.add_argument("--remote", required=True)
    p.add_argument("--branch", default="main")
    p.add_argument("--authorize-replace", action="store_true")
    p.add_argument("--confirm-replace", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(json.dumps(plan(args.repo, reported_size_kb=args.reported_size_kb),
                         indent=1))
    elif args.command == "prepare":
        print(json.dumps(prepare(args.repo, args.out, message=args.message,
                                 reported_size_kb=args.reported_size_kb),
                         indent=1))
    elif args.command == "verify":
        print(json.dumps(verify(args.fresh), indent=1))
    elif args.command == "status":
        print(json.dumps(resume(args.state), indent=1))
    else:
        print(json.dumps(replace_remote(
            args.state, remote=args.remote, branch=args.branch,
            authorize=args.authorize_replace, confirm=args.confirm_replace),
            indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
