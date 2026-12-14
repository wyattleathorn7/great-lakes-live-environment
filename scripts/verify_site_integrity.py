#!/usr/bin/env python3
"""Verify the complete deployable site tree before it is published.

Unlike ``validate_outputs.py`` (which checks the root product contract), this
gate walks *every* file under ``site/`` -- including the ``_basin``,
``_continental`` and ``_global`` coverage variants -- and verifies:

* every Git-tracked site asset exists on disk (when run inside the repo);
* every data asset is non-empty (explicit placeholders excepted);
* every PNG fully decodes;
* every KML parses as XML;
* every JSON parses, and every ``metadata.json`` satisfies the product
  metadata contract;
* every KML href / legend image that points back at this Pages site resolves
  to an existing local asset.

It never writes anything.  Failures are reported as ``FAIL <path>: <reason>``
and the exit code is 1 if anything fails.

Usage:
    python scripts/verify_site_integrity.py [--site site] [--base-url URL]
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

from remote_content import (InvalidRemoteContent, validate_json_bytes,
                            validate_kml_bytes, validate_metadata_json_bytes,
                            validate_png_bytes)

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_EMPTY = {".nojekyll", ".gitkeep"}
IMG_SRC_RE = re.compile(r'<img[^>]+src="([^"]+)"', re.IGNORECASE)


def _relative(path, root):
    return str(Path(path).relative_to(root))


def _tracked_site_paths(repo_root, site_root):
    """Return Git-tracked paths under site/, or None when unavailable."""
    if Path(site_root).resolve() != (Path(repo_root) / "site").resolve():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z", "--", "site"],
            capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return [p for p in result.stdout.decode("utf-8", "surrogateescape").split("\0") if p]


def _walk(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            yield Path(dirpath) / name


def _kml_references(raw, tree):
    hrefs = []
    for element in tree.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "href" and element.text and element.text.strip():
            hrefs.append(element.text.strip())
    hrefs.extend(IMG_SRC_RE.findall(raw.decode("utf-8", "replace")))
    return hrefs


def _resolve_reference(href, kml_path, site_root, base_url):
    href = href.strip()
    if not href:
        return None
    if base_url:
        prefix = base_url.rstrip("/") + "/"
        if href.startswith(prefix):
            rest = href[len(prefix):].split("?", 1)[0].split("#", 1)[0]
            return site_root / rest if rest else None
    parts = urllib.parse.urlsplit(href)
    if parts.scheme or parts.netloc:
        return None  # external reference: not ours to resolve
    if not parts.path:
        return None
    return (kml_path.parent / urllib.parse.unquote(parts.path)).resolve()


def _validate_file(path, site_root, base_url, failures):
    rel = _relative(path, site_root)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        failures.append((rel, f"unreadable: {exc}"))
        return
    if not raw and path.name not in ALLOWED_EMPTY:
        failures.append((rel, "zero-byte file"))
        return
    suffix = path.suffix.lower()
    try:
        if suffix == ".png":
            validate_png_bytes(raw, what=rel)
        elif suffix == ".kml":
            tree = validate_kml_bytes(raw, what=rel)
            for href in _kml_references(raw, tree):
                target = _resolve_reference(href, path, site_root, base_url)
                if target is None:
                    continue
                if not target.is_file():
                    failures.append(
                        (rel, f"KML reference does not resolve: {href}"))
        elif suffix == ".json":
            if path.name == "metadata.json":
                validate_metadata_json_bytes(raw, what=rel)
            else:
                validate_json_bytes(raw, what=rel)
    except InvalidRemoteContent as exc:
        failures.append((rel, str(exc)))


def check_site(site_root, base_url=None, repo_root=REPO_ROOT):
    """Return a list of (relative_path, reason) failures."""
    site_root = Path(site_root)
    failures = []
    if not site_root.is_dir():
        return [(str(site_root), "site directory does not exist")]
    for path in _walk(site_root):
        _validate_file(path, site_root, base_url, failures)

    tracked = _tracked_site_paths(repo_root, site_root)
    if tracked is not None:
        for rel in tracked:
            if not (Path(repo_root) / rel).is_file():
                failures.append((rel, "tracked site asset missing from working tree"))
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", default=str(REPO_ROOT / "site"),
                        help="site tree to verify (default: <repo>/site)")
    parser.add_argument("--base-url", default=os.environ.get("PAGES_BASE_URL"),
                        help="public Pages base URL used to resolve KML hrefs")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    args = parser.parse_args(argv)

    failures = check_site(args.site, args.base_url, Path(args.repo_root))
    for rel, reason in failures:
        print(f"FAIL {rel}: {reason}")
    checked = sum(1 for _ in _walk(Path(args.site))) if Path(args.site).is_dir() else 0
    print(f"site integrity: {checked} files checked, {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
