#!/usr/bin/env python3
"""Assemble and verify a GLLE Pages payload without committing to Git.

Baseline = durable retained product artifacts (or a materialized copy of
them). Updates = newly generated product artifacts. Unchanged products are
carried forward. Verification covers expected products, KML entry points,
image references, metadata tokens, and the site shell. Dry-run by default.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import deployment_state
from remote_content import InvalidRemoteContent, validate_png_bytes
from site_asset_contract import NA_LIVE_COVERAGE_SUFFIXES
from version_token import source_token

KML_NS = "{http://www.opengis.net/kml/2.2}"
GENERATED_ROOTS = ("site/", "kml/", "output/")
# Retired from the active product contract but still carried in the exact live
# baseline for byte identity. They are never expected to update.
RETIRED_PRODUCTS = {
    "cloud_cover_na_continental", "wind_na_continental",
    "air_temperature_na_continental", "precipitation_na_continental",
}


class AssemblyError(RuntimeError):
    pass


def product_dirs(site_root) -> set[str]:
    site_root = Path(site_root)
    return {p.parent.name for p in site_root.rglob("metadata.json")}


def active_products(site_root) -> set[str]:
    return product_dirs(site_root) - RETIRED_PRODUCTS


def shell_files(site_root) -> dict[str, bool]:
    site_root = Path(site_root)
    return {"index.html": (site_root / "index.html").is_file(),
            ".nojekyll": (site_root / ".nojekyll").is_file()}


def load_preserved(path) -> dict:
    return json.loads(Path(path).read_text())


def baseline_artifact_map(preserved: dict, site_root) -> dict:
    """Map an artifact stream to the current product directories it serves."""
    products = product_dirs(site_root)
    result = {}
    for name, info in sorted(preserved.items()):
        stream = name[len("site-"):] if name.startswith("site-") else name
        stream = stream.replace("-", "_")
        served = sorted(p for p in products
                        if p == stream or p.startswith(stream + "_"))
        if served:
            result[name] = {"artifact_id": str(info["id"]),
                            "digest": info.get("digest"),
                            "created": info.get("created"),
                            "verified": bool(info.get("verified")),
                            "products": served}
    return result


def resolve_baseline(state: dict, preserved: dict, site_root) -> dict:
    """Prefer the 10-success ring; fall back to the preserved current set."""
    mapping = baseline_artifact_map(preserved, site_root)
    by_product = {p: entry for entry in mapping.values()
                  for p in entry["products"]}
    rings = (((state or {}).get("snapshot_retention") or {}).get("products")
             or {})
    resolved = {}
    for product, entry in sorted(by_product.items()):
        ring = (rings.get(product) or {}).get("success_ring") or []
        resolved[product] = {
            "artifact_id": ring[0] if ring else entry["artifact_id"],
            "source": "success_ring" if ring else "preserved_current",
            "digest": entry.get("digest") if not ring else None,
        }
    return resolved


def _copy_baseline(baseline_root: Path, out_dir: Path) -> None:
    source = baseline_root / "site"
    if not source.is_dir():
        raise AssemblyError(f"baseline site missing: {source}")
    shutil.copytree(source, out_dir / "site")
    if (baseline_root / "kml").is_dir():
        shutil.copytree(baseline_root / "kml", out_dir / "kml")


def _overlay(update_root: Path, out_dir: Path, expected: set[str],
             *, allow_new_product=False) -> dict:
    update_root = Path(update_root)
    report = {"changed": [], "ignored_state": [], "rejected": []}
    staged = {}
    for path in sorted(p for p in update_root.rglob("*") if p.is_file()):
        rel = path.relative_to(update_root).as_posix()
        if rel.startswith("output/"):
            report["ignored_state"].append(rel)
            continue
        if not (rel.startswith("site/") or rel.startswith("kml/")):
            report["rejected"].append((rel, "outside site/kml"))
            continue
        parts = rel.split("/")
        if rel.startswith("site/") and len(parts) > 2 and parts[1] != "kml":
            product = parts[1]
            if product not in expected and not allow_new_product:
                report["rejected"].append((rel, f"unknown product {product}"))
                continue
        staged[rel] = path
    # Validate each product update atomically before overlaying anything.
    products = {rel.split("/")[1] for rel in staged
                if rel.startswith("site/") and rel.split("/")[1] != "kml"}
    for product in sorted(products):
        product_files = {rel for rel in staged
                         if rel.startswith(f"site/{product}/")}
        has_meta = f"site/{product}/metadata.json" in product_files
        has_png = f"site/{product}/current.png" in product_files
        if not has_meta or not has_png:
            report["rejected"].append(
                (product, "incomplete update: metadata.json/current.png required"))
            for rel in list(staged):
                if rel.startswith(f"site/{product}/"):
                    del staged[rel]
            continue
        try:
            meta = json.loads((staged[f"site/{product}/metadata.json"]).read_text())
        except Exception as exc:  # noqa: BLE001
            report["rejected"].append((product, f"bad metadata: {exc}"))
            for rel in list(staged):
                if rel.startswith(f"site/{product}/"):
                    del staged[rel]
            continue
        if str(meta.get("update_status", "")).lower() in ("failed", "error"):
            report["rejected"].append((product, "metadata reports failed update"))
            for rel in list(staged):
                if rel.startswith(f"site/{product}/"):
                    del staged[rel]
    for rel, source in sorted(staged.items()):
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        report["changed"].append(rel)
    return report


def _resolve_href(href: str, base_url: str) -> str | None:
    href = href.split("?", 1)[0]
    base = base_url.rstrip("/") + "/"
    if href.startswith(base):
        return href[len(base):]
    if href.startswith("http"):
        return None
    return href.lstrip("./")


def _ground_overlay_tokens(kml_path: Path) -> list[str]:
    tokens = []
    try:
        root = ET.parse(kml_path).getroot()
    except ET.ParseError as exc:
        raise AssemblyError(f"{kml_path}: malformed KML: {exc}") from exc
    for overlay in root.iter(f"{KML_NS}GroundOverlay"):
        for href in overlay.iter(f"{KML_NS}href"):
            text = (href.text or "").strip()
            if "?v=" in text:
                tokens.append(text.split("?v=", 1)[1].split("&", 1)[0])
    return tokens


def verify_payload(payload_root, *, base_url: str,
                   expected_products: set[str] | None = None) -> dict:
    payload_root = Path(payload_root)
    site = payload_root / "site"
    if not site.is_dir():
        raise AssemblyError(f"payload site missing: {site}")
    products = product_dirs(site)
    expected = expected_products or active_products(site)
    failures = []
    missing = sorted(expected - products)
    if missing:
        failures.append(f"missing products: {missing[:10]}")
    for product in sorted(products):
        directory = site / product
        if not (directory / "current.png").is_file():
            failures.append(f"{product}: current.png missing")
        if not (directory / "metadata.json").is_file():
            failures.append(f"{product}: metadata.json missing")
    shell = shell_files(site)
    for name, present in shell.items():
        if not present:
            failures.append(f"site shell missing: {name}")
    zero = []
    for path in site.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(site).as_posix()
        if path.stat().st_size == 0 and path.name != ".nojekyll":
            zero.append(rel)
        if path.suffix.lower() == ".png":
            try:
                validate_png_bytes(path.read_bytes(), what=rel)
            except InvalidRemoteContent as exc:
                failures.append(str(exc))
    if zero:
        failures.append(f"zero-byte assets: {zero[:10]}")
    tokens = set()
    for meta in site.rglob("metadata.json"):
        try:
            data = json.loads(meta.read_text())
        except Exception:  # noqa: BLE001
            failures.append(f"{meta.relative_to(site)}: malformed metadata")
            continue
        raw = data.get("source_version")
        if raw:
            tokens.add(str(raw))
            tokens.add(source_token(str(raw)))
    root_kmLs = sorted((site / "kml").glob("*.kml"))
    live_kmLs = sorted((site / "kml" / "live").glob("*.kml"))
    if not root_kmLs or not live_kmLs:
        failures.append("KML entry points missing")
    for kml in root_kmLs + live_kmLs:
        try:
            root = ET.parse(kml).getroot()
        except ET.ParseError as exc:
            failures.append(f"{kml.name}: malformed KML ({exc})")
            continue
        for href in root.iter(f"{KML_NS}href"):
            text = (href.text or "").strip()
            if not text or text.startswith("mailto:"):
                continue
            rel = _resolve_href(text, base_url)
            if rel is None:
                failures.append(f"{kml.name}: foreign href {text[:80]}")
                continue
            if not (site / rel).is_file():
                failures.append(f"{kml.name}: href target missing {rel}")
        if kml.parent.name == "live":
            for token in _ground_overlay_tokens(kml):
                if token not in tokens:
                    failures.append(f"{kml.name}: token {token!r} not in metadata")
    if (site / "wind_global").exists():
        from wind_global_contract import check_wind_global
        for rel, reason in check_wind_global(site, base_url):
            failures.append(f"wind_global: {rel}: {reason}")
    manifest, manifest_sha = deployment_state.payload_manifest(site)
    return {"ok": not failures, "failures": failures,
            "products": len(products), "active_products": len(expected),
            "files": len(manifest["files"]),
            "manifest_sha256": manifest_sha,
            "total_bytes": sum(f["bytes"] for f in manifest["files"])}


def assemble(baseline_root, update_roots, out_dir, *, repo_root=".",
             base_url: str, allow_new_product=False) -> dict:
    baseline_root, out_dir = Path(baseline_root), Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    _copy_baseline(baseline_root, out_dir)
    expected = active_products(out_dir / "site")
    retired_present = sorted(product_dirs(out_dir / "site") & RETIRED_PRODUCTS)
    overlays = []
    for update in update_roots:
        overlays.append(_overlay(Path(update), out_dir, expected,
                                 allow_new_product=allow_new_product))
    verification = verify_payload(out_dir, base_url=base_url,
                                  expected_products=expected)
    return {"baseline": str(baseline_root),
            "updates": [str(u) for u in update_roots],
            "expected_products": len(expected),
            "retired_products_present": retired_present,
            "overlays": overlays, "verification": verification}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("resolve")
    p.add_argument("--state", required=True)
    p.add_argument("--preserved", required=True)
    p.add_argument("--site", default="site")
    p.add_argument("--out", required=True)
    p = sub.add_parser("assemble")
    p.add_argument("--baseline-root", required=True)
    p.add_argument("--update-root", action="append", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--repo-root", default=".")
    p.add_argument("--base-url", default="https://wyattleathorn7.github.io/great-lakes-live-environment")
    p.add_argument("--report", required=True)
    p.add_argument("--allow-new-product", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "resolve":
        state = deployment_state.load(args.state)
        result = resolve_baseline(state, load_preserved(args.preserved),
                                  args.site)
        Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"products": len(result),
                          "from_ring": sum(1 for v in result.values()
                                           if v["source"] == "success_ring")},
                         indent=1))
        return 0
    report = assemble(args.baseline_root, args.update_root, args.out,
                      repo_root=args.repo_root, base_url=args.base_url,
                      allow_new_product=args.allow_new_product)
    Path(args.report).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["verification"], indent=1))
    return 0 if report["verification"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
