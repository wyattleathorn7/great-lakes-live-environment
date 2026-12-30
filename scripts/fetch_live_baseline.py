#!/usr/bin/env python3
"""Materialize the currently served Pages site as an artifact-only baseline.

The fast lane refreshes only two products. Starting from a frozen repository
checkout would regress products published by other cadences; starting from the
exact currently served site preserves them byte-for-byte. Every listed path is
fetched with retries and must return a non-empty 200 response; any failure
fails closed before a deployment intent is recorded.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

UA = {"User-Agent": "great-lakes-live-environment baseline/1"}


def live_paths(site: Path) -> list[str]:
    return sorted(p.relative_to(site).as_posix() for p in site.rglob("*")
                  if p.is_file() and not p.name.startswith("._")
                  and p.name != ".nojekyll")


def fetch_one(base_url: str, rel: str, out: Path,
              attempts: int = 3, timeout: int = 60) -> tuple[str, int, str]:
    url = base_url.rstrip("/") + "/" + rel
    last = ""
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            if resp.status != 200 or not body:
                last = f"status={resp.status} bytes={len(body)}"
            else:
                target = out / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
                return rel, len(body), hashlib.sha256(body).hexdigest()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last = f"{type(exc).__name__}: {exc}"
    return rel, 0, f"FAIL: {last}"


def _http_text(url: str, attempts: int = 3, timeout: int = 60):
    """Fetch decoded text; None on 404, raise after retries otherwise."""
    last = ""
    for _ in range(attempts):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            last = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError) as exc:
            last = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"fetch failed for {url}: {last}")


def wind_global_rels(base_url: str, fetch_text) -> list[str]:
    """Site-relative wind_global paths referenced by the live loader.

    The Global Wind generation lives only in artifact-deployed site
    content (never in the git checkout), so the tracked-path baseline
    cannot enumerate it. Crawl loader -> parent -> children/field KMLs
    and collect every referenced wind_global path. Returns [] when no
    loader is deployed yet. ``fetch_text(url)`` returns text or None
    on 404.
    """
    base = base_url.rstrip("/")
    loader_url = base + "/wind_global/loader.kml"
    loader = fetch_text(loader_url)
    if not loader:
        return []
    rels = {"wind_global/loader.kml", "wind_global/metadata.json",
            "wind_global/current.png"}
    seen: set[str] = set()
    queue = [loader_url]
    while queue:
        url = queue.pop()
        if url in seen:
            continue
        seen.add(url)
        text = loader if url == loader_url else fetch_text(url)
        if not text:
            raise RuntimeError(f"wind_global KML missing on live site: {url}")
        for href in re.findall(r"<href>([^<]*)</href>", text):
            prefix = base + "/wind_global/"
            if not href.startswith(prefix):
                continue
            rel = href[len(base) + 1:]
            rels.add(rel)
            if rel.endswith(".kml"):
                queue.append(href)
    return sorted(rels)


def materialize(site: Path, out: Path, base_url: str, workers: int = 8,
                attempts: int = 3) -> dict:
    paths = live_paths(site)
    if not paths:
        raise ValueError(f"no baseline paths found under {site}")
    out.mkdir(parents=True, exist_ok=True)
    if (site / ".nojekyll").is_file():
        # Pages does not serve the zero-byte marker; recreate it locally so
        # staged artifacts retain the exact 257-file payload identity.
        (out / ".nojekyll").write_bytes(b"")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(
            lambda rel: fetch_one(base_url, rel, out, attempts), paths))
    failed = [(rel, digest) for rel, _, digest in results if digest.startswith("FAIL")]
    if failed:
        raise RuntimeError(f"live baseline fetch failed for {len(failed)} path(s): "
                           f"{failed[:5]}")
    # Global Wind is artifact-deployed only (never in the git checkout),
    # so crawl its live hierarchy explicitly — every lane's baseline
    # must carry wind_global/loader.kml and its generation, or the
    # LIVE WIND KML's Global Coverage NetworkLink cannot resolve.
    wg_rels = [r for r in wind_global_rels(
        base_url, lambda u: _http_text(u, attempts)) if r not in set(paths)]
    if wg_rels:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            wg_results = list(pool.map(
                lambda rel: fetch_one(base_url, rel, out, attempts), wg_rels))
        wg_failed = [(rel, d) for rel, _, d in wg_results if d.startswith("FAIL")]
        if wg_failed:
            raise RuntimeError(
                f"wind_global baseline fetch failed for {len(wg_failed)} "
                f"path(s): {wg_failed[:5]}")
        results += wg_results
        print(f"live baseline: +{len(wg_results)} wind_global files")
    total = sum(size for _, size, _ in results)
    print(f"live baseline: {len(results)} files, {total} bytes from {base_url}")
    return {"files": len(results), "bytes": total,
            "manifest": hashlib.sha256("\n".join(
                f"{rel} {digest}" for rel, _, digest in sorted(results)).encode()).hexdigest()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", required=True, help="checkout site tree for the path list")
    parser.add_argument("--out", required=True, help="artifact-only payload directory")
    parser.add_argument("--base-url", required=True, help="public Pages base URL")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        report = materialize(Path(args.site), Path(args.out), args.base_url, args.workers)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"baseline_manifest_sha256={report['manifest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
