#!/usr/bin/env python3
"""Persist validated fast-lane builder outputs into main.

Only the exact generated paths belonging to a product artifact are accepted;
unexpected paths, symlinks, missing required files and malformed content are
refused before anything is written.  The resulting Git update is a plain
fast-forward push (never force), and the deployment ref is then synchronized
with the same server-enforced API update.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from remote_content import (InvalidRemoteContent, validate_json_bytes,
                            validate_kml_bytes, validate_metadata_json_bytes,
                            validate_png_bytes)

COVERAGE = ("", "_basin", "_continental", "_global")
SITE_FILES = ("current.png", "legend.png", "metadata.json")
REQUIRED_SITE_FILES = ("current.png", "metadata.json")


class PersistError(RuntimeError):
    """Refuse to persist."""


def expected_paths(product, files):
    """Allowlist for one product artifact, derived from its own KML name."""
    kml_names = {Path(path).name for path in files if path.endswith(".kml")}
    if len(kml_names) != 1:
        raise PersistError(
            f"{product}: expected exactly one KML name, found {sorted(kml_names)}")
    kml = kml_names.pop()
    allowed = set()
    for suffix in COVERAGE:
        for name in SITE_FILES:
            allowed.add(f"site/{product}{suffix}/{name}")
    for base in ("site/kml", "site/kml/live", "kml"):
        allowed.add(f"{base}/{kml}")
    allowed.add(f"output/state/{product}.json")
    return allowed, kml


def _validate_file(rel, path):
    data = path.read_bytes()
    if rel.endswith(".png"):
        validate_png_bytes(data, what=rel)
    elif rel.endswith(".kml"):
        validate_kml_bytes(data, what=rel)
    elif rel.endswith(".json"):
        if Path(rel).name == "metadata.json":
            validate_metadata_json_bytes(data, what=rel)
        else:
            validate_json_bytes(data, what=rel)


def plan(artifact_roots):
    """Return {relative path: source Path} for all validated artifacts."""
    planned = {}
    for product, root in sorted(artifact_roots.items()):
        root = Path(root)
        if not root.is_dir():
            raise PersistError(f"{product}: artifact directory missing: {root}")
        files = []
        for path in root.rglob("*"):
            if path.is_symlink():
                raise PersistError(f"{product}: symlink in artifact: {path}")
            if path.is_file():
                files.append(path.relative_to(root).as_posix())
        allowed, kml = expected_paths(product, files)
        unexpected = sorted(set(files) - allowed)
        if unexpected:
            raise PersistError(f"{product}: unexpected artifact paths: {unexpected}")
        missing = []
        for suffix in COVERAGE:
            for name in REQUIRED_SITE_FILES:
                rel = f"site/{product}{suffix}/{name}"
                if rel not in files:
                    missing.append(rel)
        if f"site/kml/{kml}" not in files or f"site/kml/live/{kml}" not in files:
            missing.append(f"site/kml[/live]/{kml}")
        if missing:
            raise PersistError(f"{product}: missing required outputs: {missing}")
        for rel in files:
            try:
                _validate_file(rel, root / rel)
            except InvalidRemoteContent as exc:
                raise PersistError(f"{product}: invalid artifact content: {exc}") from exc
            if rel in planned and planned[rel] != root / rel:
                raise PersistError(f"duplicate generated path across artifacts: {rel}")
            planned[rel] = root / rel
        print(f"{product}: {len(files)} validated files (kml {kml})")
    if not planned:
        raise PersistError("no artifacts to persist")
    return planned


def _git(*args, check=True):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise PersistError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def apply_plan(checkout, planned, message, push):
    checkout = Path(checkout)
    if _git("-C", str(checkout), "status", "--porcelain").stdout.strip():
        raise PersistError("checkout is not clean before persistence")
    for rel, source in sorted(planned.items()):
        target = checkout / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    paths = sorted(planned)
    _git("-C", str(checkout), "add", "--", *paths)
    status = _git("-C", str(checkout), "status", "--porcelain").stdout.splitlines()
    changed = {line[3:] for line in status if line.strip()}
    unexpected = changed - set(paths)
    if unexpected:
        raise PersistError(f"unexpected staged paths: {sorted(unexpected)}")
    if not changed:
        print("nothing to commit: generated outputs already match main")
        return _git("-C", str(checkout), "rev-parse", "HEAD").stdout.strip()
    _git("-C", str(checkout), "commit", "-q", "-m", message)
    commit = _git("-C", str(checkout), "rev-parse", "HEAD").stdout.strip()
    print(f"persisted {len(changed)} generated files in commit {commit}")
    if push:
        result = _git("-C", str(checkout), "push", "origin", "HEAD:main",
                      check=False)
        if result.returncode != 0:
            raise PersistError(
                f"fast-forward push rejected (main advanced?): {result.stderr.strip()}")
        print("fast-forward pushed to main")
    return commit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkout", default=".")
    parser.add_argument("--artifact", action="append", default=[],
                        help="product=path (repeatable)")
    parser.add_argument("--commit-message", default="Persist fast-lane generated outputs")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    roots = {}
    for pair in args.artifact:
        if "=" not in pair:
            print(f"FAIL: malformed --artifact {pair!r}", file=sys.stderr)
            return 2
        product, path = pair.split("=", 1)
        roots[product] = path
    try:
        planned = plan(roots)
        if args.check_only:
            print(f"check-only: {len(planned)} files would be persisted")
            return 0
        commit = apply_plan(args.checkout, planned, args.commit_message,
                            args.push)
    except (OSError, PersistError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"content_commit={commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
