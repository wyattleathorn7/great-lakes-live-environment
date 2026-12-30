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
  * Legacy compatibility: the pre-cutover hierarchy
    (loader -> parent_lod46_1024_field.kml -> 46 children + field layers)
    is accepted only in that exact legacy layout and is validated
    structurally (inventory, hrefs, bounds, PNG decode, content id) so the
    live baseline can be carried forward and rolled back until the first
    combined-format generation is published. A malformed legacy tree still
    fails closed.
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
LEGACY_LOADER_HREF_RE = re.compile(
    r"^(https?://.+?)/wind_global/generations/([^/]+)"
    r"/parent_lod46_1024_field\.kml$")
LEGACY_PNG_SUBDIRS = ("streamlet_raster", "field_layer_div4")
LEGACY_GLOBAL_W = 4096
LEGACY_TILE_W = 1024
LEGACY_GLOBAL_H = 2048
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
    mode = "combined"
    if not match:
        match = LEGACY_LOADER_HREF_RE.match(href)
        mode = "legacy"
    if not match:
        raise ValueError(
            "loader href is not <base>/wind_global/generations/<gen>/"
            f"parent.kml (or the legacy parent_lod46_1024_field.kml): {href}")
    base, gen = match.group(1), match.group(2)
    if not GEN_ID_RE.match(gen):
        raise ValueError(
            f"loader generation id is not a 16-hex content id: {gen!r}")
    leaf = ("parent.kml" if mode == "combined"
            else "parent_lod46_1024_field.kml")
    if base_url:
        want = (base_url.rstrip("/")
                + f"/{WIND}/generations/{gen}/{leaf}")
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
    if mode == "combined":
        expected_counts = {"tiles": gw.BANDS * gw.TILES,
                           "children": gw.BANDS}
    else:
        expected_counts = {"streamlets": 184, "field": 46,
                           "children": 46}
    if meta.get("counts") != expected_counts:
        raise ValueError(
            f"metadata counts {meta.get('counts')!r} != expected "
            f"{expected_counts!r}")
    return {"site": site_root, "gen": gen, "base": base, "href": href,
            "meta": meta, "mode": mode, "leaf": leaf}


def _content_generation_id(gen_dir):
    """Combined layout content id (sorted relative PNG path).

    Hash order is sorted relative path, independent of filesystem
    enumeration order. The combined builder hashes ``tiles/`` in this
    order, so any changed, added or swapped PNG changes the digest.
    Legacy layouts use ``_legacy_content_generation_id`` instead.
    """
    gen_dir = Path(gen_dir)
    rels = []
    for root, dirs, files in os.walk(gen_dir):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".png"):
                rels.append(
                    (Path(root) / name).relative_to(gen_dir).as_posix())
    digest = hashlib.sha256()
    for rel in sorted(rels):
        digest.update(rel.encode())
        digest.update((gen_dir / rel).read_bytes())
    return digest.hexdigest()[:16]


def _legacy_content_generation_id(gen_dir):
    """Legacy layout content id in the legacy builder's real hash order.

    The legacy builder created its staging subdirectories in the order
    ``streamlet_raster``, ``field_layer_div4``, ``children`` and hashed
    PNGs while walking that tree with ``os.walk``. ``os.walk`` visits
    directories in creation order, so the legacy digest hashes
    ``streamlet_raster`` files sorted by name first, then
    ``field_layer_div4`` files sorted by name. Reading those two
    directories directly reproduces that order without depending on the
    current filesystem enumeration order. Only legacy layouts use this
    rule; combined layouts use ``_content_generation_id``.
    """
    gen_dir = Path(gen_dir)
    digest = hashlib.sha256()
    for sub in LEGACY_PNG_SUBDIRS:
        folder = gen_dir / sub
        if folder.is_symlink() or not folder.is_dir():
            continue
        paths = sorted(
            (p for p in folder.iterdir()
             if p.name.endswith(".png") and p.is_file()
             and not p.is_symlink()),
            key=lambda p: p.name)
        for path in paths:
            digest.update(path.relative_to(gen_dir).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _expected_generation_files(gw, mode):
    if mode == "combined":
        expected = {"parent.kml"}
        expected |= {f"children/child_{band:03d}.kml"
                     for band in range(gw.BANDS)}
        expected |= {f"tiles/band_{band:03d}_t{tile}.png"
                     for band in range(gw.BANDS) for tile in range(gw.TILES)}
        return expected
    expected = {
        "parent_lod46_1024_field.kml",
        "field_parent.kml",
        "field_ext_0.kml",
        "field_ext_1.kml",
        "field_ext_2.kml",
    }
    expected |= {f"children/child_{band:03d}.kml"
                 for band in range(gw.BANDS)}
    expected |= {f"streamlet_raster/band_{band:03d}_t{tile}.png"
                 for band in range(gw.BANDS) for tile in range(gw.TILES)}
    expected |= {f"field_layer_div4/field_band_{band:02d}.png"
                 for band in range(gw.BANDS)}
    return expected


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
    if gen_dir.is_symlink():
        failures.append((f"{WIND}/generations/{gen}",
                         "generation directory must be a real directory "
                         "(symlink not allowed)"))
        return
    if not gen_dir.is_dir():
        failures.append((f"{WIND}/generations/{gen}",
                         "loader generation directory missing"))
        return
    expected = _expected_generation_files(gw, ctx["mode"])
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
    png_dirs = (("tiles",) if ctx["mode"] == "combined"
                else LEGACY_PNG_SUBDIRS)
    if any((gen_dir / sub).is_dir()
           and not (gen_dir / sub).is_symlink() for sub in png_dirs):
        if ctx["mode"] == "legacy":
            content_id = _legacy_content_generation_id(gen_dir)
        else:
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
    if gen_dir.is_symlink() or not gen_dir.is_dir():
        return  # already reported by _check_files
    if ctx["mode"] == "legacy":
        _check_legacy_kml(site_root, ctx, failures)
    else:
        try:
            gw.validate_generation(str(gen_dir), base, gen)
        except (ValueError, OSError) as exc:
            for line in str(exc).splitlines():
                line = line.strip()
                if line and not line.startswith(
                        "generation validation failed"):
                    failures.append((gen_rel, line))
    if ctx["mode"] == "legacy":
        _check_external_refs(site_root, ctx, failures)
        return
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
    _check_external_refs(site_root, ctx, failures)


def _check_external_refs(site_root, ctx, failures):
    """No external asset dependencies (src=...) or data URIs anywhere."""
    gen = ctx["gen"]
    site_root = Path(site_root)
    gen_dir = site_root / WIND / "generations" / gen
    kml_paths = [site_root / WIND / "loader.kml"]
    if gen_dir.is_dir() and not gen_dir.is_symlink():
        kml_paths += sorted(gen_dir.rglob("*.kml"))
    for path in kml_paths:
        if not path.is_file() or path.is_symlink():
            continue
        text = path.read_bytes().decode("utf-8", "replace")
        for src in SRC_ATTR_RE.findall(text):
            failures.append((_rel(path, site_root),
                             "unexpected external asset reference "
                             f"{src[:80]}"))


def _check_legacy_kml(site_root, ctx, failures):
    """Validate the pre-cutover hierarchy (parent -> children + field)."""
    gw = _gw()
    gen, base = ctx["gen"], ctx["base"]
    site_root = Path(site_root)
    gen_dir = site_root / WIND / "generations" / gen
    gen_base = f"{base}/{WIND}/generations/{gen}"
    gen_rel = f"{WIND}/generations/{gen}"
    box_re = re.compile(
        r"<LatLonBox><north>([^<]+)</north><south>([^<]+)</south>"
        r"<east>([^<]+)</east><west>([^<]+)</west></LatLonBox>")
    expected_child_hrefs = [
        f"{gen_base}/children/child_{band:03d}.kml"
        for band in range(gw.BANDS)]
    parent_path = gen_dir / "parent_lod46_1024_field.kml"
    if parent_path.is_file() and not parent_path.is_symlink():
        try:
            proot = _parse_kml(parent_path)
        except ValueError as exc:
            failures.append((_rel(parent_path, site_root), str(exc)))
            proot = None
        if proot is not None:
            links = list(proot.iter(f"{KML_NS}NetworkLink"))
            hrefs = []
            for link in links:
                got = _href_texts(link)
                if len(got) != 1:
                    failures.append((_rel(parent_path, site_root),
                                     "NetworkLink must carry exactly one href"))
                    continue
                hrefs.append(got[0])
            expected = expected_child_hrefs + [
                f"{gen_base}/field_parent.kml"]
            if hrefs != expected:
                missing = sorted(set(expected) - set(hrefs))
                extra = sorted(set(hrefs) - set(expected))
                if missing or extra:
                    failures.append((
                        _rel(parent_path, site_root),
                        f"references wrong: missing={missing[:5]} "
                        f"extra={extra[:5]}"))
                else:
                    failures.append((
                        _rel(parent_path, site_root),
                        "references are out of order"))
            if proot.findtext(f".//{KML_NS}Region") is None or \
                    len(list(proot.iter(f"{KML_NS}Region"))) != gw.BANDS:
                failures.append((_rel(parent_path, site_root),
                                 "expected the 46 legacy band Regions"))
    field_parent = gen_dir / "field_parent.kml"
    if field_parent.is_file() and not field_parent.is_symlink():
        try:
            froot = _parse_kml(field_parent)
            got = []
            for link in froot.iter(f"{KML_NS}NetworkLink"):
                hrefs = _href_texts(link)
                if len(hrefs) == 1:
                    got.append(hrefs[0])
            expected = [f"{gen_base}/field_ext_{c}.kml" for c in range(3)]
            if got != expected:
                failures.append((_rel(field_parent, site_root),
                                 "field_ext references wrong or out of "
                                 "order"))
        except ValueError as exc:
            failures.append((_rel(field_parent, site_root), str(exc)))
    chunks = (list(range(0, 20)), list(range(20, 40)),
              list(range(40, 46)))
    for ci, bands in enumerate(chunks):
        fp = gen_dir / f"field_ext_{ci}.kml"
        if not fp.is_file() or fp.is_symlink():
            continue
        try:
            eroot = _parse_kml(fp)
        except ValueError as exc:
            failures.append((_rel(fp, site_root), str(exc)))
            continue
        overlays = list(eroot.iter(f"{KML_NS}GroundOverlay"))
        if len(overlays) != len(bands):
            failures.append((_rel(fp, site_root),
                             f"expected {len(bands)} field GroundOverlays, "
                             f"found {len(overlays)}"))
        for band, overlay in zip(bands, overlays):
            hrefs = _href_texts(overlay)
            want = (f"{gen_base}/field_layer_div4/"
                    f"field_band_{band:02d}.png")
            if hrefs != [want]:
                failures.append((_rel(fp, site_root),
                                 f"unexpected field href {hrefs[:1]}"))
            hi, lo = gw.band_bounds(band)
            box = overlay.find(f"{KML_NS}LatLonBox")
            values = []
            if box is not None:
                for tag in ("north", "south", "east", "west"):
                    try:
                        values.append(float(box.findtext(f"{KML_NS}{tag}")))
                    except (TypeError, ValueError):
                        values = []
                        break
            if (len(values) != 4
                    or abs(values[0] - hi) > 1e-6
                    or abs(values[1] - lo) > 1e-6
                    or abs(values[2] - 180.0) > 1e-9
                    or abs(values[3] + 180.0) > 1e-9):
                failures.append((_rel(fp, site_root),
                                 f"field band {band:02d} LatLonBox mismatch"))
    for band in range(gw.BANDS):
        cp = gen_dir / "children" / f"child_{band:03d}.kml"
        if not cp.is_file() or cp.is_symlink():
            continue
        try:
            croot = _parse_kml(cp)
        except ValueError as exc:
            failures.append((_rel(cp, site_root), str(exc)))
            continue
        overlays = list(croot.iter(f"{KML_NS}GroundOverlay"))
        expected = [
            f"{gen_base}/streamlet_raster/band_{band:03d}_t{tile}.png"
            for tile in range(gw.TILES)]
        got = []
        for overlay in overlays:
            hrefs = _href_texts(overlay)
            if len(hrefs) != 1:
                failures.append((_rel(cp, site_root),
                                 "tile GroundOverlay must carry exactly "
                                 "one href"))
                continue
            got.append(hrefs[0])
        if got != expected:
            failures.append((_rel(cp, site_root),
                             "legacy tile references wrong or out of order"))
        hi, lo = gw.band_bounds(band)
        boxes = [(float(a), float(b), float(c), float(d))
                 for a, b, c, d in box_re.findall(
                     cp.read_text(encoding="utf-8"))]
        expect_boxes = [(hi, lo, gw.tile_lon(t)[1], gw.tile_lon(t)[0])
                        for t in range(gw.TILES)]
        if (len(boxes) != gw.TILES
                or any(abs(a - e) > 1e-6
                       for box, exp in zip(boxes, expect_boxes)
                       for a, e in zip(box, exp))):
            failures.append((_rel(cp, site_root),
                             "legacy child LatLonBox mismatch"))
    # Every href in every KML must stay inside this generation and resolve;
    # no data URIs are allowed.
    for path in sorted(gen_dir.rglob("*.kml")):
        if path.is_symlink():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            failures.append((_rel(path, site_root),
                             f"unreadable KML: {exc}"))
            continue
        if "data:" in text:
            failures.append((_rel(path, site_root), "data URI present"))
        for href in re.findall(r"<href>([^<]*)</href>", text):
            if not href.startswith(gen_base + "/"):
                failures.append((_rel(path, site_root),
                                 f"href outside generation {href[:70]}"))
                continue
            rel = href[len(gen_base) + 1:]
            target = gen_dir / rel
            if target.is_symlink() or not target.is_file():
                failures.append((_rel(path, site_root),
                                 f"missing referenced resource {rel}"))
    if not any((gen_dir / "children").glob("child_*.kml")):
        failures.append((gen_rel, "no legacy child KML documents"))


def _inspect_combined_tile(image, rel, expected_size):
    """Validate one combined gradient+streamline tile image.

    Returns ([(rel, reason)], white_pixel_count). A tile whose wind field
    never exceeds Beaufort force 1 (below 2 m/s, close to the streamline
    minimum speed) may legitimately carry no streamlines; any tile with
    force 2 or higher (>= 4 kt) must show pure white lines.
    """
    gw = _gw()
    problems = []
    if image.size != expected_size:
        return [(rel, f"tile size {image.size} != {expected_size}")], 0
    if image.mode != "RGBA":
        return [(rel, f"tile mode {image.mode!r} != 'RGBA' (gradient and "
                      "streamlines must share one RGBA image)")], 0
    image.load()
    colors = image.getcolors(maxcolors=256)
    if colors is None:
        return [(rel, "more than 256 colours: blended or unintended "
                      "pixels in combined tile")], 0
    force_rgb = {tuple(int(v) for v in row): idx
                 for idx, row in enumerate(gw._FORCE_RGB)}
    field_px = 0
    white_px = 0
    max_force = -1
    for count, (r, g, b, a) in colors:
        if a == 0:
            continue
        if a == gw.FIELD_ALPHA:
            field_px += count
            max_force = max(max_force, force_rgb.get((r, g, b), -1))
        elif a == 255 and (r, g, b) == (255, 255, 255):
            white_px += count
        else:
            return [(rel,
                     f"blended or unexpected visible pixel RGBA{(r, g, b, a)} "
                     f"(only field alpha {gw.FIELD_ALPHA} or pure "
                     "opaque white (255,255,255,255) allowed)")], 0
    if field_px == 0:
        return [(rel, "gradient layer missing from combined tile")], 0
    if white_px == 0 and max_force >= 2:
        return [(rel, "streamlines missing from combined tile (gradient "
                      f"present at Beaufort force {max_force}, no pure "
                      "white lines)")], 0
    return problems, white_px


def _check_tiles(site_root, ctx, failures):
    from PIL import Image
    gw = _gw()
    site_root = Path(site_root)
    gen = ctx["gen"]
    gen_dir = site_root / WIND / "generations" / gen
    if gen_dir.is_symlink() or not gen_dir.is_dir():
        return  # already reported by _check_files
    if ctx["mode"] == "legacy":
        _check_legacy_tiles(site_root, ctx, failures)
        return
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
            if not path.is_file() or path.is_symlink():
                continue  # missing/symlink already reported by _check_files
            rel = f"{WIND}/generations/{gen}/tiles/{name}"
            try:
                validate_png_bytes(path.read_bytes(), what=rel)
                with Image.open(path) as image:
                    if image.format != "PNG":
                        failures.append((rel, f"image format {image.format!r} "
                                              "!= PNG"))
                        continue
                    image.load()
                    problems, white_px = _inspect_combined_tile(
                        image, rel, expected_size)
                    failures.extend(problems)
                    if problems:
                        continue
                    checked += 1
                    white_total += white_px
                    if white_px:
                        tiles_with_white += 1
            except InvalidRemoteContent as exc:
                failures.append((rel, str(exc)))
            except Exception as exc:  # noqa: BLE001 - fail closed on decode
                failures.append((rel, f"unreadable tile PNG: {exc}"))
    if checked and white_total < 1000:
        failures.append((f"{WIND}/generations/{gen}",
                         "pure white streamlines missing or too few white "
                         f"pixels ({white_total})"))


def _check_legacy_tiles(site_root, ctx, failures):
    from PIL import Image
    gen = ctx["gen"]
    gen_dir = Path(site_root) / WIND / "generations" / gen
    for band in range(46):
        y0 = round(band * LEGACY_GLOBAL_H / 46)
        y1 = round((band + 1) * LEGACY_GLOBAL_H / 46)
        height = y1 - y0
        specs = [(gen_dir / "field_layer_div4" / f"field_band_{band:02d}.png",
                  (LEGACY_GLOBAL_W, height))]
        specs += [
            (gen_dir / "streamlet_raster" / f"band_{band:03d}_t{tile}.png",
             (LEGACY_TILE_W, height)) for tile in range(4)]
        for path, expected_size in specs:
            if not path.is_file() or path.is_symlink():
                continue  # already reported by _check_files
            rel = f"{WIND}/generations/{gen}/" + \
                path.relative_to(gen_dir).as_posix()
            try:
                validate_png_bytes(path.read_bytes(), what=rel)
                with Image.open(path) as image:
                    if image.format != "PNG":
                        failures.append((rel, f"image format "
                                              f"{image.format!r} != PNG"))
                    elif image.size != expected_size:
                        failures.append((rel, f"legacy PNG size {image.size} "
                                              f"!= {expected_size}"))
                    else:
                        image.load()
            except InvalidRemoteContent as exc:
                failures.append((rel, str(exc)))
            except Exception as exc:  # noqa: BLE001 - fail closed
                failures.append((rel, f"unreadable legacy PNG: {exc}"))


def _check_live_wind(site_root, ctx, failures):
    site_root = Path(site_root)
    live = site_root / LIVE_WIND_REL
    if live.is_symlink():
        failures.append((LIVE_WIND_REL,
                         "live WIND KML must be a real file (symlink not "
                         "allowed)"))
        return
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
    if (global_links[0].findtext(f"{KML_NS}visibility") or "").strip() \
            != "0":
        failures.append((LIVE_WIND_REL,
                         "Global Coverage must stay hidden by default "
                         "(Basin is the default-visible coverage)"))
    basin_overlays = [
        go for go in root.iter(f"{KML_NS}GroundOverlay")
        if (go.findtext(f"{KML_NS}name") or "").strip()
        == "Great Lakes Basin Coverage"]
    if len(basin_overlays) != 1:
        failures.append((LIVE_WIND_REL,
                         "expected exactly one Great Lakes Basin Coverage "
                         f"GroundOverlay, found {len(basin_overlays)}"))
        basin = None
    else:
        basin = basin_overlays[0]
        vis = (basin.findtext(f"{KML_NS}visibility") or "1").strip()
        if vis != "1":
            failures.append((LIVE_WIND_REL,
                             "Basin coverage must stay the default-visible "
                             f"coverage (visibility={vis!r})"))
    if basin is not None:
        parents = {child: parent for parent in root.iter()
                   for child in parent}

        def nearest_folder(node):
            node = parents.get(node)
            while node is not None and node.tag != f"{KML_NS}Folder":
                node = parents.get(node)
            return node

        g_folder = nearest_folder(global_links[0])
        b_folder = nearest_folder(basin)
        if g_folder is None or g_folder is not b_folder:
            failures.append((LIVE_WIND_REL,
                             "Global and Basin coverages must share the "
                             "coverage folder (dropdown position)"))
        else:
            order = list(g_folder)
            if order.index(global_links[0]) > order.index(basin):
                failures.append((LIVE_WIND_REL,
                                 "Global Coverage moved out of its "
                                 "dropdown position"))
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
    if wg.is_symlink():
        return [(WIND, "wind_global must be a real directory (symlink not "
                       "allowed)")]
    if not wg.exists():
        return []
    if not wg.is_dir():
        return [(WIND, "wind_global must be a directory")]
    failures = []
    try:
        ctx = resolve_current(site_root, base_url)
    except ValueError as exc:
        return [(f"{WIND}/loader.kml", str(exc))]
    try:
        _check_files(site_root, ctx, failures)
        _check_kml(site_root, ctx, failures)
        _check_tiles(site_root, ctx, failures)
        _check_live_wind(site_root, ctx, failures)
    except Exception as exc:  # noqa: BLE001 - fail closed, never crash open
        failures.append((
            f"{WIND}/generations/{ctx['gen']}",
            f"validation error: {type(exc).__name__}: {exc}"))
    return failures


def prune_stale_generations(site_root, base_url=None):
    """Remove stale wind_global generations/extras. Fails closed if invalid.

    Only touches files under site/wind_global. Returns removed relative
    paths. Raises ValueError when the loader/generation cannot be resolved,
    so a malformed product is never 'fixed' by deleting things.
    """
    site_root = Path(site_root)
    wg = site_root / WIND
    if wg.is_symlink():
        raise ValueError("wind_global is a symlink; refusing to prune")
    if not wg.exists():
        return []
    if not wg.is_dir():
        raise ValueError("wind_global is not a directory; refusing to prune")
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
