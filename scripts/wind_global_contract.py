#!/usr/bin/env python3
"""Publish-time validation contract for the Global Wind product.

Runs on the exact site tree and the staged Pages payload before deployment.
It re-reads loader.kml, metadata.json, the complete KML hierarchy and every
PNG tile from the tree under test; it never trusts builder state. It reuses
build_global_wind.validate_generation for KML layout rules and the builder
layout constants (bands, tiles, canvas size, field alpha).

Checks:
  * PNG integrity: exactly 184 tiles, each decodable PNG/RGBA at the exact
    cell size; gradient (alpha 205) and pure opaque white streamlines
    (255,255,255,255) are combined in the SAME image; no blended or
    unintended visible pixels; streamlines present across the generation.
  * KML integrity: exactly 46 child documents; parent references all 46
    children in order; each child has exactly 4 tile overlays with exact
    hrefs and bounds; every tile href resolves to a published PNG; no data
    URIs or external asset references.
  * Generation integrity: stable loader points to the current generation;
    loader, metadata and directory identifiers agree; the content id
    matches the staged PNG payload; no missing, stale or mixed-generation
    resources.
  * Deployment integrity: the live WIND KML carries exactly one Global
    Coverage NetworkLink to the stable loader (no second Global entry and
    no legacy flat global overlay); loader -> parent -> children -> PNG
    hierarchy resolves inside the tree being validated.

Fail-closed: any failure is returned as (relative_path, reason) and the
caller (verify_site_integrity / publish_payload / the workflow gate) stops
before deployment. ``prune_stale_generations`` removes only stale
wind_global generation directories and stray top-level wind_global files;
it never touches any other product (Basin included).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from remote_content import (InvalidRemoteContent, validate_metadata_json_bytes,
                            validate_png_bytes)
import publish_ledger

KML_NS = "{http://www.opengis.net/kml/2.2}"
WIND = "wind_global"
ALLOWED_TOP_FILES = ("loader.kml", "metadata.json", "current.png")
LOADER_HREF_RE = re.compile(
    r"^(https?://.+?)/wind_global/generations/([^/]+)/parent\.kml$")
GEN_ID_RE = re.compile(r"^[0-9a-f]{16}$")
SRC_ATTR_RE = re.compile(r"""\bsrc\s*=\s*["']([^"']+)["']""")
LIVE_WIND_REL = "kml/live/North_America_Live_Wind.kml"


def _gw():
    """Import builder layout constants/validator lazily (needs numpy/PIL)."""
    import build_global_wind
    return build_global_wind


def _rel(path, site_root):
    return Path(path).relative_to(site_root).as_posix()


def _parse_kml(path):
    try:
        return ET.fromstring(Path(path).read_bytes())
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"unreadable KML: {exc}") from exc


def _href_texts(node):
    return [el.text.strip() for el in node.iter(f"{KML_NS}href")
            if (el.text or "").strip()]


def resolve_current(site_root, base_url=None):
    """Resolve and agree loader, metadata and generation id. Raises ValueError."""
    site_root = Path(site_root)
    wg = site_root / WIND
    loader = wg / "loader.kml"
    if not loader.is_file():
        raise ValueError("wind_global/loader.kml missing")
    root = _parse_kml(loader)
    links = list(root.iter(f"{KML_NS}NetworkLink"))
    if len(links) != 1:
        raise ValueError(
            f"loader must carry exactly one NetworkLink, found {len(links)}")
    hrefs = _href_texts(links[0])
    if len(hrefs) != 1:
        raise ValueError(
            f"loader NetworkLink must carry exactly one href, found {len(hrefs)}")
    href = hrefs[0]
    match = LOADER_HREF_RE.match(href)
    if not match:
        raise ValueError(
            "loader href is not <base>/wind_global/generations/<gen>/parent.kml: "
            f"{href}")
    base, gen = match.group(1), match.group(2)
    if not GEN_ID_RE.match(gen):
        raise ValueError(
            f"loader generation id is not a 16-hex content id: {gen!r}")
    if base_url:
        want = (base_url.rstrip("/")
                + f"/{WIND}/generations/{gen}/parent.kml")
        if href != want:
            raise ValueError(f"loader href {href} != expected {want}")
    meta_path = wg / "metadata.json"
    if not meta_path.is_file():
        raise ValueError("wind_global/metadata.json missing")
    try:
        meta = validate_metadata_json_bytes(
            meta_path.read_bytes(), what=f"{WIND}/metadata.json")
    except InvalidRemoteContent as exc:
        raise ValueError(str(exc)) from exc
    if meta.get("product") != WIND:
        raise ValueError(
            f"metadata product {meta.get('product')!r} != {WIND!r}")
    if meta.get("generation") != gen:
        raise ValueError(
            f"metadata generation {meta.get('generation')!r} != loader "
            f"generation {gen!r}")
    if publish_ledger.parse_version_time(
            str(meta.get("source_version", ""))) is None:
        raise ValueError(
            f"metadata source_version {meta.get('source_version')!r} is not "
            "parseable")
    if publish_ledger.parse_processing_time(
            str(meta.get("processing_time_utc", ""))) is None:
        raise ValueError("metadata processing_time_utc is not parseable")
    gw = _gw()
    expected_counts = {"tiles": gw.BANDS * gw.TILES, "children": gw.BANDS}
    if meta.get("counts") != expected_counts:
        raise ValueError(
            f"metadata counts {meta.get('counts')!r} != expected "
            f"{expected_counts!r}")
    return {"site": site_root, "gen": gen, "base": base, "href": href,
            "meta": meta}


def _content_generation_id(gen_dir):
    """Same content id formula as build_global_wind.build over PNG payloads."""
    digest = hashlib.sha256()
    for root, _dirs, files in os.walk(gen_dir):
        for name in sorted(files):
            if name.endswith(".png"):
                path = Path(root) / name
                digest.update(path.relative_to(gen_dir).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _check_files(site_root, ctx, failures):
    gw = _gw()
    gen = ctx["gen"]
    wg = site_root / WIND
    for entry in sorted(wg.iterdir()):
        if entry.name == "generations":
            if entry.is_symlink() or not entry.is_dir():
                failures.append((_rel(entry, site_root),
                                 "generations must be a real directory"))
            continue
        if (entry.name in ALLOWED_TOP_FILES and entry.is_file()
                and not entry.is_symlink()):
            continue
        failures.append((_rel(entry, site_root),
                         "unexpected Global Wind resource at product root"))
    for name in ALLOWED_TOP_FILES:
        path = wg / name
        if not path.is_file():
            failures.append((f"{WIND}/{name}",
                             "missing required Global Wind file"))
    gens = wg / "generations"
    if not gens.is_dir():
        failures.append((f"{WIND}/generations",
                         "generations directory missing"))
        return
    for entry in sorted(gens.iterdir()):
        if entry.name != gen:
            failures.append((_rel(entry, site_root),
                             "stale or mixed generation resource (current "
                             f"loader generation is {gen})"))
    gen_dir = gens / gen
    if not gen_dir.is_dir():
        failures.append((f"{WIND}/generations/{gen}",
                         "loader generation directory missing"))
        return
    expected = {"parent.kml"}
    expected |= {f"children/child_{band:03d}.kml"
                 for band in range(gw.BANDS)}
    expected |= {f"tiles/band_{band:03d}_t{tile}.png"
                 for band in range(gw.BANDS) for tile in range(gw.TILES)}
    actual = set()
    for path in sorted(gen_dir.rglob("*")):
        if path.is_symlink():
            failures.append((_rel(path, site_root),
                             "symlink not allowed in Global Wind generation"))
            continue
        if path.is_file():
            actual.add(path.relative_to(gen_dir).as_posix())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        failures.append((f"{WIND}/generations/{gen}",
                         f"missing generation resources: {missing[:8]} "
                         f"({len(missing)} total)"))
    if extra:
        failures.append((f"{WIND}/generations/{gen}",
                         f"unexpected generation resources: {extra[:8]} "
                         f"({len(extra)} total)"))
    if (gen_dir / "tiles").is_dir():
        content_id = _content_generation_id(gen_dir)
        if content_id != gen:
            failures.append((f"{WIND}/generations/{gen}",
                             "generation id does not match its staged PNG "
                             f"payload (content id {content_id})"))


def _check_kml(site_root, ctx, failures):
    gw = _gw()
    gen, base = ctx["gen"], ctx["base"]
    site_root = Path(site_root)
    gen_dir = site_root / WIND / "generations" / gen
    gen_base = f"{base}/{WIND}/generations/{gen}"
    gen_rel = f"{WIND}/generations/{gen}"
    try:
        gw.validate_generation(str(gen_dir), base, gen)
    except ValueError as exc:
        for line in str(exc).splitlines():
            line = line.strip()
            if line and not line.startswith("generation validation failed"):
                failures.append((gen_rel, line))
    # Parent references exactly the 46 children in pole-to-pole order.
    parent_path = gen_dir / "parent.kml"
    if parent_path.is_file():
        try:
            proot = _parse_kml(parent_path)
        except ValueError as exc:
            failures.append((f"{gen_rel}/parent.kml", str(exc)))
            proot = None
        if proot is not None:
            links = list(proot.iter(f"{KML_NS}NetworkLink"))
            if len(links) != gw.BANDS:
                failures.append((f"{gen_rel}/parent.kml",
                                 f"expected {gw.BANDS} child NetworkLinks, "
                                 f"found {len(links)}"))
            expected_hrefs = [
                f"{gen_base}/children/child_{band:03d}.kml"
                for band in range(gw.BANDS)]
            got_hrefs = []
            for link in links:
                hrefs = _href_texts(link)
                if len(hrefs) != 1:
                    failures.append((f"{gen_rel}/parent.kml",
                                     "child NetworkLink must carry exactly "
                                     "one href"))
                    continue
                got_hrefs.append(hrefs[0])
            if got_hrefs != expected_hrefs:
                missing = sorted(set(expected_hrefs) - set(got_hrefs))
                extra = sorted(set(got_hrefs) - set(expected_hrefs))
                if missing or extra:
                    failures.append((
                        f"{gen_rel}/parent.kml",
                        f"child references wrong: missing={missing[:5]} "
                        f"extra={extra[:5]}"))
                else:
                    failures.append((f"{gen_rel}/parent.kml",
                                     "child references are out of band order"))
    # Each child: exactly 4 overlays in tile order, exact hrefs, bounds.
    for band in range(gw.BANDS):
        cp = gen_dir / "children" / f"child_{band:03d}.kml"
        if not cp.is_file():
            continue  # missing file already reported by _check_files
        try:
            croot = _parse_kml(cp)
        except ValueError as exc:
            failures.append((_rel(cp, site_root), str(exc)))
            continue
        overlays = list(croot.iter(f"{KML_NS}GroundOverlay"))
        if len(overlays) != gw.TILES:
            failures.append((_rel(cp, site_root),
                             f"expected {gw.TILES} GroundOverlays, found "
                             f"{len(overlays)}"))
        expected_hrefs = [
            f"{gen_base}/tiles/band_{band:03d}_t{tile}.png"
            for tile in range(gw.TILES)]
        got_hrefs = []
        for overlay in overlays:
            hrefs = _href_texts(overlay)
            if len(hrefs) != 1:
                failures.append((_rel(cp, site_root),
                                 "tile GroundOverlay must carry exactly one "
                                 "href"))
                continue
            got_hrefs.append(hrefs[0])
            if hrefs[0] not in expected_hrefs:
                failures.append((_rel(cp, site_root),
                                 f"unexpected tile href {hrefs[0]}"))
            elif not (gen_dir / hrefs[0].split(f"/generations/{gen}/", 1)[1]
                      ).is_file():
                failures.append((_rel(cp, site_root),
                                 f"tile href does not resolve: {hrefs[0]}"))
        if (got_hrefs != expected_hrefs
                and sorted(got_hrefs) == sorted(expected_hrefs)
                and len(got_hrefs) == len(expected_hrefs)):
            failures.append((_rel(cp, site_root),
                             "tile overlays are not in tile order"))
    # No external asset dependencies (src=...) anywhere in the hierarchy.
    kml_paths = [site_root / WIND / "loader.kml"]
    if gen_dir.is_dir():
        kml_paths += sorted(gen_dir.rglob("*.kml"))
    for path in kml_paths:
        if not path.is_file():
            continue
        text = path.read_bytes().decode("utf-8", "replace")
        for src in SRC_ATTR_RE.findall(text):
            failures.append((_rel(path, site_root),
                             "unexpected external asset reference "
                             f"{src[:80]}"))


def _check_tiles(site_root, ctx, failures):
    from PIL import Image
    gw = _gw()
    site_root = Path(site_root)
    gen = ctx["gen"]
    gen_dir = site_root / WIND / "generations" / gen
    tile_w = gw.GLOBAL_W // gw.TILES
    checked = 0
    white_total = 0
    tiles_with_white = 0
    for band in range(gw.BANDS):
        y0, y1 = gw.band_rows(band)
        expected_size = (tile_w, y1 - y0)
        for tile in range(gw.TILES):
            name = f"band_{band:03d}_t{tile}.png"
            path = gen_dir / "tiles" / name
            if not path.is_file():
                continue  # missing file already reported by _check_files
            rel = f"{WIND}/generations/{gen}/tiles/{name}"
            try:
                validate_png_bytes(path.read_bytes(), what=rel)
                with Image.open(path) as image:
                    if image.format != "PNG":
                        failures.append((rel, f"image format {image.format!r} "
                                              "!= PNG"))
                        continue
                    if image.size != expected_size:
                        failures.append((rel, f"tile size {image.size} != "
                                              f"{expected_size}"))
                        continue
                    if image.mode != "RGBA":
                        failures.append((rel, f"tile mode {image.mode!r} != "
                                              "'RGBA' (gradient and "
                                              "streamlines must share one "
                                              "RGBA image)"))
                        continue
                    image.load()
                    colors = image.getcolors(maxcolors=256)
                    if colors is None:
                        failures.append((rel, "more than 256 colours: blended "
                                              "or unintended pixels in combined "
                                              "tile"))
                        continue
                    field_px = 0
                    white_px = 0
                    bad = None
                    for count, (r, g, b, a) in colors:
                        if a == 0:
                            continue
                        if a == gw.FIELD_ALPHA:
                            field_px += count
                        elif a == 255 and (r, g, b) == (255, 255, 255):
                            white_px += count
                        else:
                            bad = (r, g, b, a)
                            break
                    if bad is not None:
                        failures.append((
                            rel,
                            f"blended or unexpected visible pixel RGBA{bad} "
                            f"(only field alpha {gw.FIELD_ALPHA} or pure "
                            "opaque white (255,255,255,255) allowed)"))
                        continue
                    if field_px == 0:
                        failures.append((rel, "gradient layer missing from "
                                              "combined tile"))
                        continue
                    if white_px == 0:
                        failures.append((rel, "streamlines missing from "
                                              "combined tile (gradient "
                                              "present, no pure white lines)"))
                        continue
                    checked += 1
                    white_total += white_px
                    tiles_with_white += 1
            except InvalidRemoteContent as exc:
                failures.append((rel, str(exc)))
            except Exception as exc:  # noqa: BLE001 - fail closed on decode
                failures.append((rel, f"unreadable tile PNG: {exc}"))
    if checked and white_total < 1000:
        failures.append((f"{WIND}/generations/{gen}",
                         "pure white streamlines missing or too few white "
                         f"pixels ({white_total})"))


def _check_live_wind(site_root, ctx, failures):
    site_root = Path(site_root)
    live = site_root / LIVE_WIND_REL
    if not live.is_file():
        failures.append((LIVE_WIND_REL,
                         "live WIND KML missing while wind_global is published"))
        return
    try:
        root = _parse_kml(live)
    except ValueError as exc:
        failures.append((LIVE_WIND_REL, str(exc)))
        return
    expected_href = ctx["base"].rstrip("/") + f"/{WIND}/loader.kml"
    global_links = [
        nl for nl in root.iter(f"{KML_NS}NetworkLink")
        if (nl.findtext(f"{KML_NS}name") or "").strip() == "Global Coverage"]
    legacy_overlays = [
        go for go in root.iter(f"{KML_NS}GroundOverlay")
        if (go.findtext(f"{KML_NS}name") or "").strip() == "Global Coverage"]
    if legacy_overlays:
        failures.append((LIVE_WIND_REL,
                         "legacy Global Coverage GroundOverlay still present"))
    if len(global_links) != 1:
        failures.append((LIVE_WIND_REL,
                         "expected exactly one Global Coverage NetworkLink, "
                         f"found {len(global_links)}"))
        return
    hrefs = _href_texts(global_links[0])
    if hrefs != [expected_href]:
        failures.append((LIVE_WIND_REL,
                         f"Global Coverage href {hrefs[:1]} != stable loader "
                         f"{expected_href}"))
    text = live.read_bytes().decode("utf-8", "replace")
    loader_mentions = text.count(f"{WIND}/loader.kml")
    if loader_mentions != 1:
        failures.append((LIVE_WIND_REL,
                         f"stable loader referenced {loader_mentions} times; "
                         "exactly one Global Wind entry allowed"))
    if "/wind_na/current.png" in text:
        failures.append((LIVE_WIND_REL,
                         "legacy flat global wind raster still referenced"))


def check_wind_global(site_root, base_url=None):
    """Return [(relative_path, reason)] for the Global Wind publish contract.

    Returns [] when the site tree has no wind_global product (pre-first-deploy
    or recovery snapshots without it). Any failure means do not deploy.
    """
    site_root = Path(site_root)
    wg = site_root / WIND
    if not wg.exists() and not wg.is_symlink():
        return []
    failures = []
    try:
        ctx = resolve_current(site_root, base_url)
    except ValueError as exc:
        return [(f"{WIND}/loader.kml", str(exc))]
    _check_files(site_root, ctx, failures)
    _check_kml(site_root, ctx, failures)
    _check_tiles(site_root, ctx, failures)
    _check_live_wind(site_root, ctx, failures)
    return failures


def prune_stale_generations(site_root, base_url=None):
    """Remove stale wind_global generations/extras. Fails closed if invalid.

    Only touches files under site/wind_global. Returns removed relative
    paths. Raises ValueError when the loader/generation cannot be resolved,
    so a malformed product is never 'fixed' by deleting things.
    """
    site_root = Path(site_root)
    wg = site_root / WIND
    if not wg.exists():
        return []
    ctx = resolve_current(site_root, base_url)
    gen = ctx["gen"]
    removed = []

    def _remove(entry):
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        removed.append(entry.relative_to(site_root).as_posix())

    gens = wg / "generations"
    if gens.is_dir() and not gens.is_symlink():
        for entry in sorted(gens.iterdir()):
            if entry.name != gen:
                _remove(entry)
    for entry in sorted(wg.iterdir()):
        if entry.name == "generations" or entry.name in ALLOWED_TOP_FILES:
            continue
        _remove(entry)
    return removed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", default="site")
    parser.add_argument("--base-url", default=os.environ.get("PAGES_BASE_URL"))
    parser.add_argument("--prune", action="store_true",
                        help="remove stale wind_global generations/extras "
                             "before validating")
    args = parser.parse_args(argv)
    site = Path(args.site)
    if args.prune:
        try:
            removed = prune_stale_generations(site, args.base_url)
        except ValueError as exc:
            print(f"FAIL wind_global prune: {exc}")
            return 1
        for rel in removed:
            print(f"pruned stale Global Wind resource: {rel}")
        print(f"wind_global prune: removed {len(removed)} stale resource(s)")
    failures = check_wind_global(site, args.base_url)
    for rel, reason in failures:
        print(f"FAIL {rel}: {reason}")
    print(f"wind_global contract: {'FAILED' if failures else 'OK'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
