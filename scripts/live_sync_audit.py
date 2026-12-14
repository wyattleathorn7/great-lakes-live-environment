#!/usr/bin/env python3
"""Diagnostic-only mirror of live fast-lane Pages files.

This replaces the former destructive live-to-repository sync in
``publish_guard.py``.  It never writes into the repository: the output
directory must live outside the working tree (normally a throwaway directory
under the system temp dir), and every downloaded asset is validated *before*
anything is written.

Run it only when you explicitly want an audit snapshot of what Pages is
currently serving:

    python scripts/live_sync_audit.py --base https://<owner>.github.io/<repo> \\
        --out "$TMPDIR/glle-live-audit"

Exit codes: 0 = complete snapshot written, 1 = fetch/validation failure
(nothing was written for the failing family), 2 = usage error.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from publish_guard import (_request_bytes, _sync_files_for_directory, _ts)
from remote_content import (InvalidRemoteContent, validate_kml_bytes,
                            validate_metadata_json_bytes, validate_png_bytes)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Root product -> the coverage variants plus the KML published with it.
FAMILIES = {
    "cloud_cover_na": ("cloud_cover_na_basin", "cloud_cover_na_continental",
                       "cloud_cover_na_global", "North_America_Live_Cloud_Cover.kml"),
    "precipitation_na": ("precipitation_na_basin", "precipitation_na_continental",
                         "precipitation_na_global", "North_America_Live_Precipitation.kml"),
}


def ensure_isolated(out):
    """Refuse any output path inside the repository (especially site/ or kml/)."""
    out = Path(out).resolve()
    repo = REPO_ROOT.resolve()
    if out == repo or repo in out.parents:
        raise SystemExit(f"refusing to write inside the repository: {out}")
    for protected in ("site", "kml", "output"):
        path = repo / protected
        if out == path or path in out.parents:
            raise SystemExit(f"refusing to write into production directory: {out}")
    return out


def _fetch_required(url, timeout):
    data = _request_bytes(url, timeout)
    if data is None:
        raise RuntimeError(f"missing (HTTP 404): {url}")
    return data


def _validate(filename, data, url):
    if filename.endswith(".png"):
        validate_png_bytes(data, what=url)
    elif filename.endswith(".json"):
        validate_metadata_json_bytes(data, what=url)
    elif filename.endswith(".kml"):
        validate_kml_bytes(data, what=url)
    else:
        raise InvalidRemoteContent(f"{url}: unexpected asset type {filename!r}")
    return data


def stage_family(base, root, members, timeout=60):
    """Download and validate one family fully in memory.

    Returns {relative_path: bytes}.  Raises before returning if any asset is
    missing, empty, truncated or malformed, so a caller can never write a
    partial family.
    """
    base = base.rstrip("/") + "/"
    meta_url = f"{base}{root}/metadata.json"
    meta = validate_metadata_json_bytes(_fetch_required(meta_url, timeout),
                                        what=meta_url)
    live_ts = _ts(meta)
    if live_ts is None:
        raise RuntimeError(f"[{root}] live metadata has no parseable timestamp")

    staged = {}
    for directory in (root,) + tuple(members[:3]):
        for filename in _sync_files_for_directory(root, directory):
            url = f"{base}{directory}/{filename}"
            staged[f"{directory}/{filename}"] = _validate(
                filename, _fetch_required(url, timeout), url)

    kml_name = members[3]
    for subdir in ("kml", "kml/live"):
        url = f"{base}{subdir}/{kml_name}"
        staged[f"{subdir}/{kml_name}"] = _validate(
            "x.kml", _fetch_required(url, timeout), url)
    return staged


def write_staged(out, staged):
    """Atomically write a fully validated staging dict.

    Every byte is first written to ``*.sync-part`` files; only when all of
    them exist are they renamed into place.  Temporary files are removed on
    every failure path.
    """
    out = Path(out)
    pending = []
    try:
        for rel, data in staged.items():
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".sync-part")
            with open(tmp, "wb") as stream:
                stream.write(data)
            pending.append((tmp, target))
        for tmp, target in pending:
            os.replace(tmp, target)
    finally:
        for tmp, _ in pending:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
    return sorted(staged)


def sync_family(base, root, out, timeout=60):
    members = FAMILIES[root]
    staged = stage_family(base, root, members, timeout=timeout)
    return write_staged(out, staged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True,
                        help="Pages base URL, e.g. https://owner.github.io/repo")
    parser.add_argument("--out", required=True,
                        help="isolated audit directory outside the repository")
    parser.add_argument("--product", action="append", default=None,
                        choices=sorted(FAMILIES),
                        help="family to mirror (repeatable; default all)")
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)

    out = ensure_isolated(args.out)
    rc = 0
    for root in (args.product or list(FAMILIES)):
        try:
            written = sync_family(args.base, root, out, timeout=args.timeout)
        except Exception as exc:  # noqa: BLE001 - report, never write partial
            print(f"[{root}] FAILED, nothing written: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            rc = 1
            continue
        print(f"[{root}] audited {len(written)} files into {out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
