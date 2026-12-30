#!/usr/bin/env python3
"""Verify the complete deployable site tree before it is published.

Unlike ``validate_outputs.py`` (which checks the root product contract), this
gate walks *every* file under ``site/`` -- including the ``_basin``
and ``_global`` coverage variants -- and verifies:

* no symlinks are present (the project has never needed them, and the Pages
  artifact would contain the link, not the bytes we validated);
* every path stays inside the deployment root;
* every Git-tracked site asset exists on disk (when run inside the repo);
* every data asset is non-empty (explicit placeholders excepted);
* every PNG fully decodes; every KML parses; every JSON parses and every
  ``metadata.json`` satisfies the product metadata contract;
* the required-asset contract holds for every product/variant directory
  (see ``site_asset_contract.py``);
* the Global Wind publish contract holds when ``wind_global/`` is present
  (see ``wind_global_contract.py``: loader/generation/metadata agreement,
  46 child KMLs, 184 combined gradient+streamline PNG tiles, pure white
  streamlines, one live Global NetworkLink to the stable loader);
* every KML href / legend image that points back at this Pages site resolves
  to an existing local asset, with query strings and fragments stripped,
  percent-decoding applied, and traversal outside the root rejected.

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
from site_asset_contract import check_contract

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_EMPTY = {".nojekyll", ".gitkeep"}
IMG_SRC_RE = re.compile(r'<img[^>]+src="([^"]+)"', re.IGNORECASE)
MALFORMED_ESCAPE_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")


class ReferenceError(ValueError):
    """A KML reference that cannot safely resolve inside the site root."""


def _relative(path, root):
    return Path(path).relative_to(root).as_posix()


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


def _scan(root):
    """Return (regular_files, symlink_paths); never follows links."""
    root = Path(root)
    files, links = [], []
    if root.is_symlink():
        return [], [root]
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in list(dirnames):
            path = base / name
            if path.is_symlink():
                links.append(path)
                dirnames.remove(name)
        for name in filenames:
            path = base / name
            if path.is_symlink():
                links.append(path)
            else:
                files.append(path)
    return files, links


def _contained(target, root):
    target = Path(os.path.normpath(str(target))).resolve()
    root = Path(root).resolve()
    return target if target == root or root in target.parents else None


def _kml_references(raw, tree):
    hrefs = []
    for element in tree.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "href" and element.text and element.text.strip():
            hrefs.append(element.text.strip())
    hrefs.extend(IMG_SRC_RE.findall(raw.decode("utf-8", "replace")))
    return hrefs


def _decode_path(path):
    if MALFORMED_ESCAPE_RE.search(path):
        raise ReferenceError(f"malformed percent escape in {path!r}")
    return urllib.parse.unquote(path)


def _resolve_reference(href, kml_path, site_root, base_url):
    """Map a KML reference to a local path, or None for external URLs.

    Raises ReferenceError for malformed URLs or paths escaping the site root.
    """
    href = href.strip()
    if not href:
        return None
    try:
        parts = urllib.parse.urlsplit(href)
    except ValueError as exc:
        raise ReferenceError(f"malformed URL {href!r}: {exc}") from exc

    if parts.scheme or parts.netloc:
        if not base_url:
            return None
        base = urllib.parse.urlsplit(base_url)
        if parts.scheme != base.scheme or parts.netloc != base.netloc:
            return None  # a different site on the same host, or external
        base_path = base.path.rstrip("/")
        if not (parts.path == base_path or parts.path.startswith(base_path + "/")):
            return None
        rest = parts.path[len(base_path):].lstrip("/")
        if not rest:
            return None
        target = Path(site_root) / _decode_path(rest)
    else:
        target = Path(kml_path).parent / _decode_path(parts.path)

    resolved = _contained(target, site_root)
    if resolved is None:
        raise ReferenceError(f"reference escapes deployment root: {href}")
    return resolved


def _validate_file(path, site_root, base_url, failures, state):
    rel = _relative(path, site_root)
    if not path.is_file():
        failures.append((rel, "not a regular file"))
        return
    try:
        raw = path.read_bytes()
    except OSError as exc:
        failures.append((rel, f"unreadable: {exc}"))
        return
    state["seen"].add(rel)
    if not raw and path.name not in ALLOWED_EMPTY:
        failures.append((rel, "zero-byte file"))
        return
    suffix = path.suffix.lower()
    try:
        if suffix == ".png":
            state["png"][rel] = validate_png_bytes(raw, what=rel)
        elif suffix == ".kml":
            tree = validate_kml_bytes(raw, what=rel)
            for href in _kml_references(raw, tree):
                try:
                    target = _resolve_reference(
                        href, path, site_root, base_url)
                except ReferenceError as exc:
                    failures.append((rel, f"KML reference rejected: {href}: {exc}"))
                    continue
                if target is not None and not target.is_file():
                    failures.append((rel, f"KML reference does not resolve: {href}"))
        elif suffix == ".json":
            if path.name == "metadata.json":
                meta = validate_metadata_json_bytes(raw, what=rel)
                state["meta"][Path(rel).parent.as_posix()] = meta
            else:
                validate_json_bytes(raw, what=rel)
    except InvalidRemoteContent as exc:
        failures.append((rel, str(exc)))


def check_site(site_root, base_url=None, repo_root=REPO_ROOT):
    """Return a list of (relative_path, reason) failures."""
    site_root = Path(site_root)
    if not site_root.is_dir():
        return [(str(site_root), "site directory does not exist")]
    failures = []
    state = {"seen": set(), "png": {}, "meta": {}}
    files, links = _scan(site_root)
    for link in links:
        failures.append((_relative(link, site_root),
                         "symlink not allowed in deployment tree"))
    for path in files:
        if _contained(path, site_root) is None:
            failures.append((_relative(path, site_root),
                             "path escapes deployment root"))
            continue
        _validate_file(path, site_root, base_url, failures, state)

    failures.extend(check_contract(
        site_root, state["seen"], state["png"], state["meta"]))

    # Publish-time Global Wind contract: independently validate the loader,
    # generation, KML hierarchy, every combined PNG tile and the live WIND
    # NetworkLink in the exact tree being published (site or staged payload).
    if (site_root / "wind_global").exists() or (
            site_root / "wind_global").is_symlink():
        try:
            from wind_global_contract import check_wind_global
        except ImportError as exc:  # fail closed when numpy/Pillow absent
            failures.append(("wind_global",
                             f"wind_global validator unavailable: {exc}"))
        else:
            failures.extend(check_wind_global(site_root, base_url))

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
    checked = len(_scan(Path(args.site))[0]) if Path(args.site).is_dir() else 0
    print(f"site integrity: {checked} files checked, {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
