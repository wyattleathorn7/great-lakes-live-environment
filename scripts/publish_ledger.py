#!/usr/bin/env python3
"""Repository-authoritative publish ledger.

The ledger records the last accepted version of every published product
directory (root and coverage variants) so that freshness decisions no longer
depend on reading the live Pages site.  It is committed together with the
accepted site tree; Git therefore makes the pair atomic (either both are in
the commit or neither is).

Ordering evidence, in priority order:
  1. a timestamp embedded in ``source_version`` when both sides have one;
  2. ``processing_time_utc`` (human format, e.g. "2026-12-13 07:00 PM EST")
     converted to UTC.

A candidate is a regression when it is provably older than the ledger, when
versions differ but cannot be ordered, or when it is missing for a product the
ledger already knows about.

CLI (used by the main publishing workflow before commit):
    python scripts/publish_ledger.py --site site \
        --ledger output/state/publish_ledger.json
Exit 0 = ledger accepted/updated, 1 = regression or unverifiable candidate.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

SCHEMA = 1
DEFAULT_LEDGER = "output/state/publish_ledger.json"

_PROC_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2})\s+(AM|PM)\s+(EST|EDT|CST|CDT|UTC|GMT)")
_ZONE_OFFSET = {"EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "UTC": 0, "GMT": 0}
_VERSION_RES = (
    re.compile(r"(\d{8})[T-](\d{4})"),
    re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2})-(\d{2})"),
)


def _sha256(path):
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_processing_time(text):
    """Convert 'YYYY-MM-DD HH:MM AM/PM TZ' to a UTC epoch, or None."""
    if not isinstance(text, str):
        return None
    match = _PROC_RE.search(text)
    if not match:
        return None
    year, month, day, hour, minute, ampm, zone = match.groups()
    hour = int(hour) % 12 + (12 if ampm == "PM" else 0)
    tz = dt.timezone(dt.timedelta(hours=_ZONE_OFFSET[zone]))
    stamp = dt.datetime(int(year), int(month), int(day), hour, int(minute),
                        tzinfo=tz)
    return int(stamp.timestamp())


def parse_version_time(version):
    """Extract a UTC epoch from known source_version timestamp shapes."""
    if not isinstance(version, str):
        return None
    match = _VERSION_RES[0].search(version)
    if match:
        try:
            return int(dt.datetime.strptime(
                match.group(1) + match.group(2), "%Y%m%d%H%M"
            ).replace(tzinfo=dt.timezone.utc).timestamp())
        except ValueError:
            return None
    match = _VERSION_RES[1].search(version)
    if match:
        try:
            y, mo, d, h, mi = (int(g) for g in match.groups())
            return int(dt.datetime(y, mo, d, h, mi,
                                   tzinfo=dt.timezone.utc).timestamp())
        except ValueError:
            return None
    return None


def capture_entry(meta_path):
    """Return the ledger entry for one metadata.json file."""
    meta_path = Path(meta_path)
    raw = meta_path.read_bytes()
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{meta_path}: malformed JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_path}: not a JSON object")
    version = meta.get("source_version")
    return {
        "source_version": version if isinstance(version, str) else "",
        "processing_time_utc": str(meta.get("processing_time_utc", "")),
        "processing_epoch": parse_processing_time(
            meta.get("processing_time_utc")),
        "version_epoch": parse_version_time(version),
        "metadata_sha256": hashlib.sha256(raw).hexdigest(),
        "current_png_sha256": _sha256(meta_path.parent / "current.png"),
        "legend_png_sha256": _sha256(meta_path.parent / "legend.png"),
    }


def capture(site_root):
    """Return {relative product directory: version state} from the tree."""
    site_root = Path(site_root)
    entries = {}
    for meta_path in sorted(site_root.rglob("metadata.json")):
        rel_dir = meta_path.parent.relative_to(site_root).as_posix()
        entries[rel_dir] = capture_entry(meta_path)
    return entries


def load(path):
    path = Path(path)
    if not path.is_file():
        return {"schema": SCHEMA, "updated_utc": None, "products": {}}
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported ledger schema")
    if not isinstance(data.get("products"), dict):
        raise ValueError(f"{path}: missing products mapping")
    return data


def check_entry(old, new):
    """Return a regression reason for one directory, or None."""
    if old.get("source_version") == new.get("source_version"):
        if (old.get("processing_epoch") is not None
                and new.get("processing_epoch") is not None
                and new["processing_epoch"] < old["processing_epoch"]):
            return "older processing time for the same source_version"
        return None
    old_v, new_v = old.get("version_epoch"), new.get("version_epoch")
    if old_v is not None and new_v is not None:
        if new_v < old_v:
            return "older source_version timestamp"
        if new_v == old_v:
            return "different source_version with an identical timestamp"
        return None
    old_p, new_p = old.get("processing_epoch"), new.get("processing_epoch")
    if old_v is None and new_v is not None:
        # Legacy accepted entry predates parseable version tokens; the
        # first ordered version bootstraps ordering from here on.
        return None
    if old_p is None or new_p is None:
        return "cannot order versions (no parseable timestamp)"
    if new_p <= old_p:
        return "not newer than the accepted version"
    return None


def check_candidate(ledger, candidate, require_all=True):
    """Return [(directory, reason)] regressions for a captured candidate."""
    problems = []
    accepted = ledger.get("products", {})
    for directory, new in sorted(candidate.items()):
        old = accepted.get(directory)
        if old is None:
            continue
        reason = check_entry(old, new)
        if reason:
            problems.append((directory, reason))
    if require_all:
        for directory in sorted(accepted):
            if directory not in candidate:
                problems.append((directory, "required product missing from candidate"))
    return problems


def merge(ledger, candidate, now=None):
    """Return a new ledger with accepted candidate entries merged in."""
    now = now or dt.datetime.now(dt.timezone.utc)
    products = dict(ledger.get("products", {}))
    for directory, entry in candidate.items():
        products[directory] = dict(entry)
    return {
        "schema": SCHEMA,
        "updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "products": dict(sorted(products.items())),
    }


def write_atomic(path, ledger):
    """Write the ledger tmp+replace; the old file survives every failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-part")
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(ledger, stream, indent=1, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", default="site")
    parser.add_argument("--ledger", default=DEFAULT_LEDGER)
    parser.add_argument("--check-only", action="store_true",
                        help="verify without writing the ledger")
    parser.add_argument("--products-file",
                        help="newline list of product roots rebuilt in this publication")
    args = parser.parse_args(argv)

    try:
        ledger = load(args.ledger)
        candidate = capture(args.site)
        if args.products_file:
            products = {line.strip() for line in
                        Path(args.products_file).read_text().splitlines()
                        if line.strip()}
            candidate = {
                directory: entry for directory, entry in candidate.items()
                if any(directory == product
                       or directory.startswith(product + "_")
                       for product in products)
            }
            if not candidate:
                raise ValueError("no rebuilt product metadata found in the site tree")
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1
    problems = check_candidate(ledger, candidate,
                               require_all=args.products_file is None)
    if problems:
        for directory, reason in problems:
            print(f"FAIL {directory}: {reason}")
        print("publish ledger: candidate regresses the accepted repository state")
        return 1
    if not args.check_only:
        write_atomic(args.ledger, merge(ledger, candidate))
        print(f"publish ledger: accepted {len(candidate)} product entries -> {args.ledger}")
    else:
        print(f"publish ledger: {len(candidate)} entries OK (not written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
